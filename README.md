# AETHER-3D — Ultra-Low-Power Local 3D Reconstruction for Apple Silicon

Reconstrucción 3D de alta precisión desde **1 sola imagen** o **múltiples fotos**, diseñada desde cero para correr **100% local en Mac Apple Silicon (M1/M2/M3/M4, 16 GB RAM)** con un tamaño de modelo compacto (cuantizado a **INT4** / **BitNet 1.58-bit**).

## Innovaciones Clave
1. **HOWL (Hierarchical Octree-Wavelet Latents):** Compresión 3D mediante Transformada Wavelet de Haar ortonormal con poda de espacio vacío.
2. **Curva de Hilbert 3D + Mamba-Style SSM Bidireccional $O(N)$:** Reemplaza la autoatención cuadrática $O(N^2)$ por un escaneo espacial lineal preservando vecindad exacta 3D, 100% compatible con Apple MPS y MLX.
3. **Condicionamiento por Rayos de Plücker:** Un único modelo unificado para **1 imagen** o **N imágenes**.
4. **Rectified Flow (1–4 pasos) + Pixel-Aligned Surface Snap:** Generación ultrarrápida anclada a precisión sub-píxel contra la(s) imagen(es) de entrada.
5. **Campo PBR Intrínseco (GGX) + Cuantización INT4 / BitNet b1.58 + Apple MLX:** Materiales des-iluminados exportables a `.glb` / `.obj` / `.ply`.

Lee el diseño matemático completo en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Instalación Rápida en Mac (Apple Silicon M1–M4)

```bash
chmod +x scripts/mac_setup.sh
./scripts/mac_setup.sh
source .venv/bin/activate
```

O manualmente:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[mac,dev]"   # En Linux/Windows usa: pip install -e ".[dev]"
```

---

## Uso por Línea de Comandos (`aether3d`)

### 1. Verificar aceleradores (Apple MLX / MPS / CUDA)
```bash
aether3d info
```

### 2. Benchmark de memoria (FP32 vs INT4 vs BitNet 1.58-bit) y latencia
```bash
aether3d benchmark --quant int4 --views 1
python scripts/benchmark_mac.py
```

### 3. Reconstruir un modelo 3D desde 1 o varias imágenes
```bash
# Modo 360° STUDIO PBR (RECOMENDADO — 360° + Atlas UV 1K BaseColor + MetallicRoughness + Normal Map en .glb)
aether3d reconstruct --images examples/test_images/complex_vintage_camera.jpg --output outputs/camera_pbr.glb --360 --mc-res 224 --bake-pbr

# Modo 360° ULTRA-RÁPIDO (HOWL 320³ ~25× + INT4 ~510 MB + Fusión 1K por vértice)
aether3d reconstruct --images examples/test_images/complex_vintage_camera.jpg --output outputs/camera_360.glb --360 --mc-res 320

# Modo 1 imagen relieve ultra-rápido (Depth-Anything-V2 ~98 MB + textura PBR 1K embebida)
aether3d reconstruct --images examples/test_images/complex_vintage_camera.jpg --output outputs/camera_hd.glb --highres

# Modo multi-imagen (hiper-preciso desde varios ángulos)
aether3d reconstruct --images vista1.png vista2.png vista3.png vista4.png --output outputs/objeto_4v.glb

# App Web 3D Local (arrastrar y soltar foto + visor 3D PBR Three.js en vivo)
aether3d studio --port 7860
```
> **Modo Híbrido Zero-Shot:** Si no pasas `--checkpoint`, AETHER-3D activa automáticamente su motor híbrido de **Visual-Hull Diferenciable + Pixel-Aligned Surface Snap + Retro-Proyección RGB**, permitiéndote generar mallas `.glb` reales en tu Mac desde el primer día. Cuando entrenes o cargues un checkpoint destilado (`--checkpoint checkpoints/aether.pt`), el flujo neuronal de 4 pasos predice también las zonas ocluidas y el PBR intrínseco completo.

### 4. Entrenamiento / Destilación + BitNet 1.58-bit QAT (Demo sin descargas)
```bash
aether3d train-demo --samples 32 --epochs 4 --qat --save-path checkpoints/demo_aether3d.pt
```

---

## Estructura del Repositorio

```text
aether3d/
├── core/         # Curva de Hilbert 3D, HOWL Wavelet Octree, Cuantización INT4 & BitNet b1.58
├── models/       # Vision Encoder (Plücker), Hilbert-SSM O(N), Rectified Flow, PBR GGX
├── geometry/     # Marching Cubes + Taubin, Pixel-Aligned Surface Snap, Exportador .glb/.obj
├── engine/       # Auto-detección Apple Silicon, Backend MLX 4-bit, Pipeline unificado
└── training/     # Losses (Flow + Wavelet + Eikonal + GGX), Dataset Procedural & Teacher Shards, QAT Trainer
```

---

## Ejecutar Pruebas
```bash
pytest
```
