# AETHER-3D: Arquitectura Técnica y Fundamentos Matemáticos

**AETHER-3D** (*Adaptive Sparse Octree-Wavelet & Hilbert-SSM 3D Reconstruction*) es una arquitectura de reconstrucción 3D diseñada desde cero para ejecutarse de forma **100% local en Apple Silicon (Mac M1/M2/M3/M4 con 16 GB de Memoria Unificada)**, logrando alta precisión geométrica y materiales PBR con una fracción mínima del cómputo y almacenamiento de los modelos en la nube.

---

## 1. Visión General del Pipeline

```mermaid
flowchart LR
    IMG["1 o N Imágenes RGB"] --> PLUCKER["Plücker Ray Conditioning (o x d, d)"]
    PLUCKER --> VENC["Vision Encoder Ligero (ConvNeXt-DW)"]
    VENC --> SSM["Hilbert-Mamba-2 3D Backbone O(N)"]
    SSM --> FLOW["Rectified Flow (1-4 Pasos)"]
    FLOW --> HOWL["HOWL: Sparse Wavelet Octree (Haar 3D)"]
    FLOW --> PBR["Intrinsic PBR Field (8 ch + GGX)"]
    HOWL --> SNAP["Differentiable Pixel-Aligned Surface Snap"]
    IMG --> SNAP
    SNAP --> MESH["Watertight Mesh + View-Weighted RGB/PBR"]
    PBR --> MESH
    MESH --> OUT[".glb / .obj / .ply"]
```

---

## 2. Los 5 Pilares Tecnológicos

### 2.1 HOWL — Representación Latente en Octree Disperso en el Dominio Wavelet (`aether3d/core/wavelet_octree.py`)
Una superficie 3D ocupa menos del 5% del volumen que la contiene. AETHER-3D descompone el campo de distancia con signo (SDF) mediante una **Transformada Wavelet Discreta de Haar 3D ortonormal**:

$$
(C_{\ell-1}, \{D_{\ell-1}^{(k)}\}_{k=1}^{7}) = \text{DWT}_{3\text{D}}(V_\ell)
$$

- **Nivel 0 ($16^3$):** Almacena la topología global y silueta en un volumen compacto.
- **Niveles superiores ($32^3 \to 64^3 \to 256^3$):** Se podan todos los nodos cuya energía wavelet $\|\mathbf{D}\|_{2} \le \tau$, conservando únicamente las celdas activas sobre la superficie.
- La reconstrucción inversa $\text{IDWT}_{3\text{D}}$ es **exacta hasta precisión de punto flotante** en nodos activos.

### 2.2 Serialización por Curva de Hilbert 3D + Backbone SSM Bidireccional $O(N)$ (`aether3d/core/hilbert3d.py`, `aether3d/models/hilbert_ssm.py`)
Los Transformers 3D tradicionales sufren complejidad cuadrática $O(N^2)$. En AETHER-3D:
1. Los vóxeles 3D se serializan usando el **algoritmo exacto de Skilling para la Curva de Hilbert 3D**, garantizando que cada par consecutivo $(h, h+1)$ en la secuencia 1D tenga **distancia Manhattan exactamente igual a 1** en el espacio 3D.
2. Un **Modelo de Espacio de Estados Selectivo Bidireccional (Mamba-style SSM)** procesa la secuencia en ambos sentidos ($h: 0 \to N-1$ y $N-1 \to 0$) en tiempo lineal $O(N)$ usando un *chunked parallel scan* 100% compatible con **Apple MPS y MLX** (sin depender de kernels CUDA propietarios).
3. Solo se insertan capas de atención cruzada esparsa cada 2 bloques para inyectar los tokens visuales multi-vista.

### 2.3 Condicionamiento Unificado 1-Vista / N-Vistas mediante Rayos de Plücker (`aether3d/models/vision_encoder.py`)
Para cada píxel de cada imagen de entrada se calcula su rayo de Plücker de 6 dimensiones:

$$
\mathbf{p} = (\mathbf{o} \times \mathbf{d},\; \mathbf{d}) \in \mathbb{R}^6
$$

Al concatenar $[\text{RGB}, \mathbf{p}] \in \mathbb{R}^9$, **exactamente la misma red neuronal** procesa tanto **1 sola imagen** (modo generativo tipo Meshy/Tripo) como **N fotografías desde múltiples ángulos** (modo reconstrucción hiper-precisa) sin cambiar de arquitectura.

### 2.4 Flujo Rectificado en 1–4 Pasos + Anclaje Diferenciable Pixel-Aligned (`aether3d/models/rectified_flow.py`, `aether3d/geometry/pixel_snap.py`)
1. **Rectified Flow:** Aprende trayectorias rectas $x_t = (1-t)x_0 + t x_1$ con velocidad objetivo $v = x_1 - x_0$, convergiendo en **1–4 pasos de integración Heun/Euler** en vez de 50 pasos DDPM.
2. **Pixel-Aligned Surface Snap:** Para eliminar el efecto "borroso" típico de modelos livianos, proyectamos la grilla 3D directamente sobre las imágenes de entrada y ejecutamos micro-iteraciones de optimización diferenciable combinando:
   - Pérdida de silueta / *Visual Hull* multi-vista
   - Regularización Eikonal ($\|\nabla \text{SDF}\|_2 = 1$)
   - Suavizado Laplaciano 3D
   - Retro-proyección de color ponderada por el coseno normal-cámara.

### 2.5 Cuantización Extrema (INT4 Empaquetado & BitNet b1.58) + Motor Apple MLX (`aether3d/core/quantization.py`, `aether3d/engine/mlx_backend.py`)
- **`Int4GroupLinear`:** Empaqueta 2 pesos de 4 bits por cada byte `uint8`, reduciendo la memoria de pesos en **~6×–7×** respecto a FP32.
- **`TernaryLinear` (BitNet b1.58):** Cuantiza pesos a $\{-1, 0, +1\} \cdot \gamma$ con *Straight-Through Estimator (STE)* para entrenamiento consciente de cuantización (QAT).
- **Apple MLX Backend:** Exporta pesos directamente a `mx.quantize` / `mx.quantized_matmul` aprovechando la Memoria Unificada Zero-Copy de Apple Silicon.

---

## 3. Estrategia de Entrenamiento: Destilación Cross-Modal (Teacher → Student)

Para entrenar AETHER-3D sin requerir un clúster de cientos de GPUs:
1. **Generación de Shards Teacher Offline:** Se utilizan modelos abiertos grandes (p. ej. TRELLIS, Hunyuan3D o activos de Objaverse-XL) para precomputar pares `(imágenes multi-vista, c2w, SDF Wavelet, Albedo PBR)`.
2. **Destilación Rectified Flow + QAT (`aether3d/training/distill.py`):** El estudiante compacto AETHER-3D se entrena con pérdida combinada (Rectified Flow + Haar Wavelet L1 + Eikonal + Shader GGX Diferenciable) activando **BitNet 1.58-bit QAT** en la segunda mitad del entrenamiento.
