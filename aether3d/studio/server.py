"""AETHER-3D v1.0 Local 3D Web Studio (Zero-Dependency HTTP Server + Three.js PBR Viewer).

Launch on Mac Apple Silicon:
    aether3d studio --port 7860
"""

from __future__ import annotations

import base64
import json
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from aether3d.engine.device import detect_best_device, hardware_summary

_STUDIO_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AETHER-3D Studio — Local Apple Silicon 3D Engine</title>
  <style>
    :root { --bg:#0b0f17; --card:#131a26; --border:#243044; --accent:#38bdf8; --accent2:#818cf8; --text:#e2e8f0; --muted:#94a3b8; }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', sans-serif; }
    body { background: var(--bg); color: var(--text); height: 100vh; display: grid; grid-template-columns: 340px 1fr; overflow: hidden; }
    aside { background: var(--card); border-right: 1px solid var(--border); padding: 20px; display: flex; flex-direction: column; gap: 16px; overflow-y: auto; }
    h1 { font-size: 1.25rem; font-weight: 700; background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .sub { font-size: 0.8rem; color: var(--muted); }
    .drop { border: 2px dashed var(--border); border-radius: 12px; padding: 20px; text-align: center; cursor: pointer; transition: 0.2s; background: rgba(56,189,248,0.03); }
    .drop:hover, .drop.drag { border-color: var(--accent); background: rgba(56,189,248,0.08); }
    .drop img { max-width: 100%; max-height: 170px; border-radius: 8px; margin-top: 8px; display: none; }
    label { font-size: 0.78rem; color: var(--muted); display: block; margin-bottom: 6px; }
    select, input[type=range] { width: 100%; background: #0d131f; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 0.86rem; }
    button { width: 100%; padding: 12px; border: none; border-radius: 10px; font-weight: 600; font-size: 0.92rem; cursor: pointer; background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #050810; transition: 0.2s; }
    button:disabled { opacity: 0.5; cursor: wait; }
    .btn-sec { background: #1e293b; color: var(--text); border: 1px solid var(--border); }
    .stats { background: #0d131f; border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 0.78rem; line-height: 1.6; color: var(--muted); }
    .stats strong { color: var(--text); }
    main { position: relative; display: flex; flex-direction: column; }
    #viewport { width: 100%; height: 100%; }
    .toolbar { position: absolute; top: 16px; right: 16px; display: flex; gap: 8px; }
    .toolbar button { width: auto; padding: 8px 14px; font-size: 0.8rem; }
    .badge { position: absolute; bottom: 16px; left: 16px; background: rgba(19,26,38,0.85); border: 1px solid var(--border); padding: 8px 14px; border-radius: 999px; font-size: 0.78rem; color: var(--muted); backdrop-filter: blur(8px); }
  </style>
</head>
<body>
  <aside>
    <div>
      <h1>AETHER-3D Studio</h1>
      <div class="sub">Local 360° PBR Engine · HOWL Sparse + INT4</div>
    </div>
    <div class="drop" id="dropZone">
      <div id="dropLabel">Arrastra una foto aquí o haz clic</div>
      <input type="file" id="fileInput" accept="image/*" hidden />
      <img id="previewImg" alt="preview" />
    </div>
    <div>
      <label>Modo de Reconstrucción</label>
      <select id="modeSelect">
        <option value="pbr360" selected>360° Studio PBR (ORM + Normal Map 1K)</option>
        <option value="fast360">360° Ultra-Rápido (HOWL 320³ + Fusión 1K)</option>
        <option value="highres">Relieve 2.5D Ultra-Nítido (~98 MB)</option>
      </select>
    </div>
    <div>
      <label>Resolución HOWL: <span id="resVal">224</span>³</label>
      <input type="range" id="resSlider" min="160" max="320" step="32" value="224" />
    </div>
    <button id="genBtn" disabled>Generar Modelo 3D (.glb)</button>
    <a id="dlLink" style="display:none;text-decoration:none;"><button class="btn-sec" type="button">Descargar .glb</button></a>
    <div class="stats" id="statsBox">Sube cualquier foto de un objeto para generar su malla 3D PBR 100% local.</div>
  </aside>
  <main>
    <div id="viewport"></div>
    <div class="toolbar">
      <button class="btn-sec" id="spinBtn">Auto-Giro: ON</button>
      <button class="btn-sec" id="wireBtn">Wireframe: OFF</button>
    </div>
    <div class="badge" id="statusBadge">Listo · Motor Local</div>
  </main>

  <script type="importmap">
    { "imports": { "three": "https://unpkg.com/three@0.169.0/build/three.module.js", "three/addons/": "https://unpkg.com/three@0.169.0/examples/jsm/" } }
  </script>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

    const container = document.getElementById('viewport');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f17);
    const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 0.05, 100);
    camera.position.set(0, 0.9, 2.3);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 2.0;

    // 3-Point Studio Lighting Rig
    scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.3));
    const key = new THREE.DirectionalLight(0xfff7ed, 2.4); key.position.set(3, 5, 4); scene.add(key);
    const rim = new THREE.DirectionalLight(0x38bdf8, 1.2); rim.position.set(-4, 3, -3); scene.add(rim);
    const grid = new THREE.GridHelper(4, 16, 0x243044, 0x162032); scene.add(grid);

    let currentObj = null, wireframe = false, selectedDataUrl = null;
    const loader = new GLTFLoader();

    function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }
    animate();
    window.addEventListener('resize', () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });

    const drop = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('previewImg');
    const genBtn = document.getElementById('genBtn');
    const resSlider = document.getElementById('resSlider');
    resSlider.oninput = () => document.getElementById('resVal').textContent = resSlider.value;

    function handleFile(file) {
      const r = new FileReader();
      r.onload = () => {
        selectedDataUrl = r.result;
        preview.src = selectedDataUrl;
        preview.style.display = 'inline-block';
        document.getElementById('dropLabel').textContent = file.name;
        genBtn.disabled = false;
      };
      r.readAsDataURL(file);
    }
    drop.onclick = () => fileInput.click();
    fileInput.onchange = e => e.target.files[0] && handleFile(e.target.files[0]);
    drop.ondragover = e => { e.preventDefault(); drop.classList.add('drag'); };
    drop.ondragleave = () => drop.classList.remove('drag');
    drop.ondrop = e => { e.preventDefault(); drop.classList.remove('drag'); e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]); };

    document.getElementById('spinBtn').onclick = (e) => {
      controls.autoRotate = !controls.autoRotate;
      e.target.textContent = `Auto-Giro: ${controls.autoRotate ? 'ON' : 'OFF'}`;
    };
    document.getElementById('wireBtn').onclick = (e) => {
      wireframe = !wireframe;
      e.target.textContent = `Wireframe: ${wireframe ? 'ON' : 'OFF'}`;
      if (currentObj) currentObj.traverse(c => { if (c.isMesh) c.material.wireframe = wireframe; });
    };

    genBtn.onclick = async () => {
      genBtn.disabled = true;
      document.getElementById('statusBadge').textContent = 'Reconstruyendo 3D PBR...';
      try {
        const resp = await fetch('/api/reconstruct', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_b64: selectedDataUrl,
            mode: document.getElementById('modeSelect').value,
            mc_res: parseInt(resSlider.value, 10),
          }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || 'Error');

        if (currentObj) scene.remove(currentObj);
        loader.load(data.glb_url, (gltf) => {
          currentObj = gltf.scene;
          const box = new THREE.Box3().setFromObject(currentObj);
          const size = box.getSize(new THREE.Vector3());
          const maxDim = Math.max(size.x, size.y, size.z) || 1;
          currentObj.scale.setScalar(1.3 / maxDim);
          const box2 = new THREE.Box3().setFromObject(currentObj);
          const center = box2.getCenter(new THREE.Vector3());
          currentObj.position.set(-center.x, -box2.min.y, -center.z);
          scene.add(currentObj);
        });

        const dl = document.getElementById('dlLink');
        dl.href = data.glb_url;
        dl.download = 'aether3d_model.glb';
        dl.style.display = 'block';
        document.getElementById('statsBox').innerHTML =
          `<strong>Vértices:</strong> ${data.vertices.toLocaleString()}<br>` +
          `<strong>Triángulos:</strong> ${data.faces.toLocaleString()}<br>` +
          `<strong>Tamaño .glb:</strong> ${data.glb_mb} MB<br>` +
          `<strong>Tiempo:</strong> ${data.total_sec}s`;
        document.getElementById('statusBadge').textContent = 'Completado · Listo para girar 360°';
      } catch (err) {
        document.getElementById('statusBadge').textContent = 'Error: ' + err.message;
      } finally {
        genBtn.disabled = false;
      }
    };
  </script>
</body>
</html>
"""


def run_studio_server(host: str = "127.0.0.1", port: int = 7860) -> None:
    """Start the local AETHER-3D Web Studio server."""
    out_dir = Path(tempfile.gettempdir()) / "aether3d_studio_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                raw = _STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/info":
                self._send_json(200, hardware_summary())
                return

            if self.path.startswith("/outputs/"):
                fname = Path(self.path).name
                fpath = out_dir / fname
                if fpath.exists():
                    raw = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "model/gltf-binary")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/reconstruct":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                b64_str = body["image_b64"].split(",")[-1]
                img_bytes = base64.b64decode(b64_str)

                job_id = uuid.uuid4().hex[:8]
                in_path = out_dir / f"in_{job_id}.png"
                glb_name = f"aether3d_{job_id}.glb"
                glb_path = out_dir / glb_name
                in_path.write_bytes(img_bytes)

                mode = body.get("mode", "pbr360")
                mc_res = int(body.get("mc_res", 224))
                dev = detect_best_device()

                if mode == "highres":
                    from aether3d.geometry.highres_reconstruct import reconstruct_highres_single_image

                    res = reconstruct_highres_single_image(in_path, output_path=glb_path, grid_res=320, device=dev)
                    verts, faces, total_s = len(res.mesh.vertices), len(res.mesh.faces), res.timings_sec["total_sec"]
                else:
                    from aether3d.engine.neural_360 import reconstruct_360_single_image

                    res = reconstruct_360_single_image(
                        in_path,
                        output_path=glb_path,
                        mc_resolution=mc_res,
                        quantize_int4=True,
                        bake_pbr_uv=(mode == "pbr360"),
                        device=dev,
                    )
                    verts, faces, total_s = len(res.mesh.vertices), len(res.mesh.faces), res.timings_sec["total_sec"]

                self._send_json(
                    200,
                    {
                        "glb_url": f"/outputs/{glb_name}",
                        "vertices": verts,
                        "faces": faces,
                        "glb_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
                        "total_sec": round(total_s, 2),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    print(f"AETHER-3D Studio running at http://{host}:{port} | Hardware: {hardware_summary()['selected_torch_device']}")
    server = ThreadingHTTPServer((host, port), Handler)
    server.serve_forever()
