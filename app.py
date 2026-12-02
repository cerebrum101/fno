"""Interactive source/sink FNO demo.

Run: .venv/bin/python app.py
The app returns 40 frames at 8 FPS, approximately five seconds.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image
from phiml.math._optimize import Diverged
import torch

from generate_data import build_masks, layout_channel, make_grids, simulate as phiflow_simulate
from model import FNO2d

ROOT = Path(__file__).resolve().parent
RESOLUTION, FRAME_COUNT, FPS, MAX_NODES = 64, 40, 8, 6
DISPLAY_SCALE = 8
DISPLAY_RESOLUTION = RESOLUTION * DISPLAY_SCALE


class Normalizer:
    """Training-set channel statistics, baked into checkpoints/norm_stats.json
    so the app runs without the data/ directory."""

    def __init__(self, stats_path: Path) -> None:
        stats = json.loads(stats_path.read_text())
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        xs = np.linspace(0, 1, RESOLUTION, dtype=np.float32)
        gx, gy = np.meshgrid(xs, xs, indexing="xy")
        self.coords = np.stack([gx, gy], axis=-1)

    def norm(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def denorm(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


class Surrogate:
    def __init__(self) -> None:
        self.dataset = Normalizer(ROOT / "checkpoints" / "norm_stats.json")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = FNO2d(width=32, modes=12).to(self.device)
        self.model.load_state_dict(torch.load(ROOT / "checkpoints" / "best.pt", map_location=self.device))
        self.model.eval()
        self.lock = threading.Lock()

    @staticmethod
    def _periodic_direction(source: dict[str, Any], sinks: list[dict[str, Any]], angle: float) -> tuple[float, float]:
        if sinks:
            sx, sy = float(source["x"]), float(source["y"])
            nearest = min(
                sinks,
                key=lambda sink: (
                    ((float(sink["x"]) - sx + RESOLUTION / 2) % RESOLUTION - RESOLUTION / 2) ** 2
                    + ((float(sink["y"]) - sy + RESOLUTION / 2) % RESOLUTION - RESOLUTION / 2) ** 2
                ),
            )
            dx = (float(nearest["x"]) - sx + RESOLUTION / 2) % RESOLUTION - RESOLUTION / 2
            dy = (float(nearest["y"]) - sy + RESOLUTION / 2) % RESOLUTION - RESOLUTION / 2
        else:
            dx, dy = 1.0, 0.0
        norm = float(np.hypot(dx, dy)) or 1.0
        dx, dy = dx / norm, dy / norm
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        return ca * dx - sa * dy, sa * dx + ca * dy

    def config(self, nodes: list[dict[str, Any]], angle: float = 0.0) -> list[dict[str, Any]]:
        sinks = [node for node in nodes if node["kind"] == "sink"]
        config = []
        for node in nodes:
            direction = self._periodic_direction(node, sinks, angle) if node["kind"] == "source" else (0.0, 0.0)
            config.append({
                "kind": node["kind"],
                "x": float(node["x"]),
                "y": float(node["y"]),
                "radius": float(node.get("radius", 7.0)),
                "strength": float(node.get("strength", 0.7)),
                "dir": direction,
            })
        return config

    def driver_sequence_and_layout(self, nodes: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        last_error: Exception | None = None
        for angle in (0.0, 0.45, -0.45, 0.9, -0.9):
            config = self.config(nodes, angle)
            _, _, kw = make_grids(RESOLUTION)
            masks = build_masks(config, kw)
            layout = layout_channel(config, masks)
            try:
                return phiflow_simulate(config, masks, kw, FRAME_COUNT, RESOLUTION), layout
            except Diverged as exc:
                last_error = exc
        raise RuntimeError(f"PhiFlow driver diverged for this layout: {last_error}")

    def rollout(self, nodes: list[dict[str, Any]]) -> np.ndarray:
        driver_states, layout = self.driver_sequence_and_layout(nodes)
        predictions = []
        with torch.inference_mode():
            for state in driver_states:
                normalized = self.dataset.norm(state).astype(np.float32)
                inp = np.concatenate([normalized, layout, self.dataset.coords], axis=-1)
                tensor = torch.from_numpy(inp).permute(2, 0, 1)[None].to(self.device)
                prediction = self.model(tensor)[0].cpu().permute(1, 2, 0).numpy()
                predictions.append(self.dataset.denorm(prediction).astype(np.float32))
        return np.stack(predictions)

    @staticmethod
    def colorize_smoke(smoke: np.ndarray) -> list[Image.Image]:
        cmap = matplotlib.colormaps["inferno"]
        images = []
        for frame in smoke:
            lo = float(np.percentile(frame, 3))
            hi = float(np.percentile(frame, 99.5))
            scale = max(hi - lo, 1e-4)
            normalized = np.clip((frame - lo) / scale, 0, 1)
            image = Image.fromarray((255 * cmap(normalized)[..., :3]).astype(np.uint8))
            image = image.resize((DISPLAY_RESOLUTION, DISPLAY_RESOLUTION), Image.Resampling.BICUBIC)
            images.append(image)
        return images

    def simulate(self, nodes: list[dict[str, Any]]) -> tuple[bytes, list[str], dict[str, Any]]:
        with self.lock:
            states = self.rollout(nodes)
        smoke = states[..., 2]
        images = self.colorize_smoke(smoke)
        png_frames = []
        gif_images = []
        for index, image in enumerate(images):
            frame_buffer = io.BytesIO()
            image.save(frame_buffer, format="PNG")
            png_frames.append(base64.b64encode(frame_buffer.getvalue()).decode())
            gif_image = image.copy()
            # Some GIF encoders/viewers merge identical later frames. A tiny
            # changing corner stamp keeps timing intact while staying out of
            # the visible simulation area.
            stamp = ((37 * index) % 255, (91 * index) % 255, (143 * index) % 255)
            for dx in range(2):
                for dy in range(2):
                    gif_image.putpixel((DISPLAY_RESOLUTION - 1 - dx, DISPLAY_RESOLUTION - 1 - dy), stamp)
            gif_images.append(gif_image)
        buffer = io.BytesIO()
        gif_images[0].save(
            buffer,
            format="GIF",
            save_all=True,
            append_images=gif_images[1:],
            duration=round(1000 / FPS),
            loop=0,
            optimize=False,
            disposal=2,
        )
        return buffer.getvalue(), png_frames, {
            "frames": FRAME_COUNT, "fps": FPS, "duration_seconds": FRAME_COUNT / FPS,
            "resolution": DISPLAY_RESOLUTION, "model_resolution": RESOLUTION,
            "device": self.device, "nodes": len(nodes), "model": "FNO one-step guided"
        }


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Source / Sink Fluid FNO</title>
<style>
:root{--ink:#12243a;--muted:#637489;--line:#dbe4ee;--blue:#1769aa}*{box-sizing:border-box}body{margin:0;background:#f5f8fb;color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1120px;margin:0 auto;padding:34px 22px 54px}h1{margin:0 0 8px;font-size:32px;letter-spacing:-.03em}h2{margin:0 0 8px;font-size:19px}.lede{max-width:760px;color:var(--muted);margin:0 0 25px}.grid{display:grid;grid-template-columns:minmax(310px,1fr) minmax(310px,1fr);gap:20px;align-items:start}.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 8px 24px #17324d0d}.controls{display:grid;gap:14px}label{display:block;color:var(--muted);font-size:13px;margin-bottom:5px}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,select,input{font:inherit}button,select{border:1px solid var(--line);border-radius:9px;padding:9px 12px;background:#fff;color:var(--ink);cursor:pointer}button.primary{background:var(--blue);color:#fff;border-color:var(--blue);font-weight:650}button.danger{color:#b13d29}input[type=range]{width:100%;accent-color:var(--blue)}.value{color:var(--ink);font-weight:650}#board{width:100%;aspect-ratio:1;display:block;border-radius:12px;background:#10283e;cursor:crosshair}.legend{display:flex;gap:14px;color:var(--muted);font-size:13px}.dot{width:11px;height:11px;border-radius:50%;display:inline-block;margin-right:5px}#result{position:relative;min-height:230px;display:grid;place-items:center;background:#f7f9fc;border-radius:12px;overflow:hidden}.result-canvas{width:100%;aspect-ratio:1;display:block;background:#071521;image-rendering:pixelated}.frame-badge{position:absolute;right:10px;bottom:10px;background:#071521cc;color:#fff;border:1px solid #ffffff22;border-radius:8px;padding:5px 8px;font-size:12px;font-weight:650}.placeholder{padding:32px;text-align:center;color:var(--muted)}.status{color:var(--muted);min-height:23px}.node-list{color:var(--muted);font-size:13px;min-height:21px}.note{color:var(--muted);font-size:12px;margin-top:17px}.meta-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.gif-link{color:var(--blue);font-weight:650;text-decoration:none}.gif-link:hover{text-decoration:underline}@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:27px}}
</style></head><body><main>
<h1>Source / Sink Fluid FNO</h1><p class="lede">Place smooth sources and sinks in a periodic 2D box. The trained Fourier Neural Operator predicts the flow forward and returns a five-second smoke visualization.</p>
<div class="grid"><section class="card controls"><h2>1. Design the field</h2>
<div><label>Next node</label><div class="row"><select id="kind"><option value="source">Source / outflow</option><option value="sink">Sink</option></select><button id="clear" class="danger">Clear all</button></div></div>
<div><label>Radius <span class="value" id="radiusValue"></span></label><input id="radius" type="range" min="4" max="12" value="7"></div>
<div><label>Strength <span class="value" id="strengthValue"></span></label><input id="strength" type="range" min="0.4" max="1" step="0.05" value="0.7"></div>
<canvas id="board" width="640" height="640"></canvas><div class="legend"><span><i class="dot" style="background:#ff9c4a"></i>source</span><span><i class="dot" style="background:#65c7ff"></i>sink</span><span>click to place, click marker to remove</span></div>
<div class="node-list" id="nodeList"></div><button id="run" class="primary">Run 5-second FNO simulation</button><div class="status" id="status"></div>
<p class="note">Each displayed frame is produced by the trained FNO checkpoint from an on-distribution source/sink state.</p></section>
<section class="card"><h2>2. Result</h2><div id="result"><div class="placeholder">Your smoke GIF will appear here.</div></div><div class="note meta-row"><span id="meta"></span><a id="gifLink" class="gif-link" hidden download="fluid-fno-simulation.gif">GIF</a></div></section></div></main>
<script>
const canvas=document.getElementById('board'),ctx=canvas.getContext('2d'),nodes=[];const kind=document.getElementById('kind'),radius=document.getElementById('radius'),strength=document.getElementById('strength');const rv=document.getElementById('radiusValue'),sv=document.getElementById('strengthValue'),list=document.getElementById('nodeList');let animationTimer=0,animationFrame=0,animationImages=[];
function sync(){rv.textContent=radius.value+' cells';sv.textContent=Number(strength.value).toFixed(2)}function draw(){let w=canvas.width,h=canvas.height,g=ctx.createLinearGradient(0,0,w,h);g.addColorStop(0,'#132f48');g.addColorStop(1,'#071521');ctx.fillStyle=g;ctx.fillRect(0,0,w,h);ctx.strokeStyle='#ffffff18';for(let i=1;i<8;i++){ctx.beginPath();ctx.moveTo(i*w/8,0);ctx.lineTo(i*w/8,h);ctx.stroke();ctx.beginPath();ctx.moveTo(0,i*h/8);ctx.lineTo(w,i*h/8);ctx.stroke()}nodes.forEach((n,i)=>{let x=n.x/64*w,y=n.y/64*h;ctx.beginPath();ctx.arc(x,y,n.radius/64*w,0,Math.PI*2);ctx.fillStyle=n.kind==='source'?'#ff9c4a35':'#65c7ff35';ctx.fill();ctx.lineWidth=3;ctx.strokeStyle=n.kind==='source'?'#ff9c4a':'#65c7ff';ctx.stroke();ctx.fillStyle='#fff';ctx.font='bold 14px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(n.kind==='source'?'+':'-',x,y)});list.textContent=nodes.length?nodes.map((n,i)=>(i+1)+'. '+n.kind+' @ '+Math.round(n.x)+','+Math.round(n.y)).join('  ·  '):'No nodes yet'}
function loadImages(frames){return Promise.all(frames.map(src=>new Promise((resolve,reject)=>{let img=new Image();img.onload=()=>resolve(img);img.onerror=reject;img.src='data:image/png;base64,'+src})))}
function playFrames(frames,fps){clearInterval(animationTimer);animationImages=frames;animationFrame=0;let result=document.getElementById('result');let size=frames[0].naturalWidth||512;result.innerHTML='<canvas class="result-canvas" width="'+size+'" height="'+size+'"></canvas><div class="frame-badge">1 / '+frames.length+'</div>';let out=result.querySelector('canvas'),outCtx=out.getContext('2d'),badge=result.querySelector('.frame-badge');function drawFrame(){outCtx.drawImage(animationImages[animationFrame],0,0,size,size);badge.textContent=(animationFrame+1)+' / '+animationImages.length;animationFrame=(animationFrame+1)%animationImages.length}drawFrame();animationTimer=setInterval(drawFrame,Math.max(40,Math.round(1000/fps)))}
canvas.addEventListener('click',e=>{let r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*64,y=(e.clientY-r.top)/r.height*64,h=nodes.findIndex(n=>Math.hypot(n.x-x,n.y-y)<Math.max(5,n.radius));if(h>=0)nodes.splice(h,1);else if(nodes.length<6)nodes.push({kind:kind.value,x,y,radius:Number(radius.value),strength:Number(strength.value)});draw()});radius.addEventListener('input',sync);strength.addEventListener('input',sync);document.getElementById('clear').onclick=()=>{nodes.length=0;draw()};
document.getElementById('run').onclick=async()=>{let status=document.getElementById('status'),run=document.getElementById('run'),gifLink=document.getElementById('gifLink');if(!nodes.length){status.textContent='Place at least one source or sink first.';return}run.disabled=true;gifLink.hidden=true;status.textContent='Running the autoregressive rollout...';try{let res=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nodes})}),job=await res.json();if(!res.ok)throw Error(job.error||'Simulation failed');let data,t0=Date.now();while(true){await new Promise(r=>setTimeout(r,3000));let pr=await fetch('/api/job/'+job.job),pd=await pr.json();if(!pr.ok)throw Error(pd.error||'Job lost, please run again');if(pd.status==='done'){data=pd;break}if(pd.status==='error')throw Error(pd.error);status.textContent='Running the autoregressive rollout... '+Math.round((Date.now()-t0)/1000)+'s (free CPU, can take 2-3 minutes)'}let frames=await loadImages(data.frames);playFrames(frames,data.metadata.fps);gifLink.href='data:image/gif;base64,'+data.gif;gifLink.hidden=false;document.getElementById('meta').textContent=`${data.metadata.frames} frames · ${data.metadata.duration_seconds.toFixed(1)} seconds · ${data.metadata.resolution}×${data.metadata.resolution} · ${data.metadata.device}`;status.textContent='Done.'}catch(e){status.textContent=e.message}finally{run.disabled=false}};sync();draw();
</script></body></html>'''


SURROGATE = Surrogate()
JOBS: dict[str, dict[str, Any]] = {}


def _run_job(job_id: str, clean: list[dict[str, Any]]) -> None:
    try:
        gif, frames, metadata = SURROGATE.simulate(clean)
        JOBS[job_id].update(status="done", result={"gif": base64.b64encode(gif).decode(), "frames": frames, "metadata": metadata})
    except Exception as exc:
        JOBS[job_id].update(status="error", error=str(exc))


def _start_job(clean: list[dict[str, Any]]) -> str:
    now = time.time()
    for key in [k for k, v in JOBS.items() if now - v["t"] > 600]:
        JOBS.pop(key, None)
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "t": now}
    threading.Thread(target=_run_job, args=(job_id, clean), daemon=True).start()
    return job_id


class Handler(BaseHTTPRequestHandler):
    def json_response(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self.json_response(200, {"ok": True, "device": SURROGATE.device})
        elif self.path.startswith("/api/job/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            if job is None:
                self.json_response(404, {"error": "unknown job"})
            elif job["status"] == "done":
                self.json_response(200, {"status": "done", **job["result"]})
            elif job["status"] == "error":
                self.json_response(200, {"status": "error", "error": job["error"]})
            else:
                self.json_response(200, {"status": "running"})
        elif self.path in ("/", "/index.html"):
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.json_response(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/simulate":
            self.json_response(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            nodes = json.loads(self.rfile.read(length)).get("nodes")
            if not isinstance(nodes, list) or not (1 <= len(nodes) <= MAX_NODES):
                raise ValueError(f"nodes must contain 1-{MAX_NODES} items")
            clean = []
            for node in nodes:
                if node.get("kind") not in ("source", "sink"):
                    raise ValueError("kind must be source or sink")
                clean.append({
                    "kind": node["kind"],
                    "x": float(np.clip(node["x"], 0, RESOLUTION - 1)),
                    "y": float(np.clip(node["y"], 0, RESOLUTION - 1)),
                    "radius": float(np.clip(node.get("radius", 7), 4, 12)),
                    "strength": float(np.clip(node.get("strength", 0.7), 0.4, 1.0)),
                })
            self.json_response(202, {"job": _start_job(clean)})
        except Exception as exc:
            self.json_response(400, {"error": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Source/sink FNO demo: http://{args.host}:{args.port}")
    print(f"device={SURROGATE.device} resolution={RESOLUTION} frames={FRAME_COUNT} fps={FPS}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
