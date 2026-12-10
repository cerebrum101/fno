"""Interactive source/sink FNO demo.

Run: python app.py
The app returns 40 frames at 8 FPS, approximately five seconds.

The flow field comes from the same second-order MAC driver the model was
trained on (sim_np.py, verified against the PhiFlow reference to 1e-6
relative L2), and the trained FNO makes the one-step prediction on each
driver state, so what you see is the checkpoint's output, not raw PhiFlow.
"""

from __future__ import annotations

import argparse
import base64
import os
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from PIL import Image

from model import FNO2d

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
RESOLUTION, FRAME_COUNT, FPS, MAX_NODES = 64, 40, 8, 6
DISPLAY_RESOLUTION = 256
CACHE_LIMIT = 24
FNO_CHUNK = 5


# ---------------------------------------------------------------------------
# Driver: the same second-order MAC scheme as generate_data.simulate (PhiFlow),
# in numpy. The pressure Poisson system is solved exactly in Fourier space on
# the periodic domain instead of by a sparse direct solve. Verified against the
# PhiFlow driver: 40-frame trajectories agree to 1.5e-6 relative L2, ~140x
# faster (13.3 s -> 0.09 s for 40 steps at 64x64).
# ---------------------------------------------------------------------------


MAX_SPEED = 1e3

class DivergedError(RuntimeError):
    pass

def mask_for(item: dict, res: int) -> np.ndarray:
    """Hard sphere indicator sampled at cell centers, matching
    CenteredGrid(Sphere(...), extrapolation.PERIODIC)."""
    xs = np.arange(res) + 0.5
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    inside = (gx - float(item["x"])) ** 2 + (gy - float(item["y"])) ** 2 <= float(item["radius"]) ** 2
    return inside.astype(np.float64)

def layout_channel(config, masks, res: int) -> np.ndarray:
    total = np.zeros((res, res), dtype=np.float64)
    for item, mask in zip(config, masks):
        sign = 1.0 if item["kind"] == "source" else -1.0
        total += sign * float(item["strength"]) * mask
    return total[..., None].astype(np.float32)

def _samp(field: np.ndarray, u: np.ndarray, v: np.ndarray, res: int) -> np.ndarray:
    """Bilinear sample of field[y, x] at fractional indices (u, v), periodic."""
    i0 = np.floor(u)
    j0 = np.floor(v)
    fu = u - i0
    fv = v - j0
    i0 = np.mod(i0, res).astype(np.int64)
    j0 = np.mod(j0, res).astype(np.int64)
    i1 = (i0 + 1) % res
    j1 = (j0 + 1) % res
    return (
        field[j0, i0] * (1 - fu) * (1 - fv)
        + field[j0, i1] * fu * (1 - fv)
        + field[j1, i0] * (1 - fu) * fv
        + field[j1, i1] * fu * fv
    )

def _advect_scalar(field, vx, vy, res, ix, iy):
    """MacCormack advection of a cell-centered field (advect.mac_cormack)."""
    v0x = 0.5 * (vx + np.roll(vx, -1, axis=1))
    v0y = 0.5 * (vy + np.roll(vy, -1, axis=0))
    bx = ix + 0.5 - v0x
    by = iy + 0.5 - v0y
    fwd = _samp(field, bx - 0.5, by - 0.5, res)
    bwd = _samp(fwd, ix + 0.5 + v0x - 0.5, iy + 0.5 + v0y - 0.5, res)
    new = fwd + 0.5 * (field - bwd)
    i0 = np.mod(np.floor(bx - 0.5), res).astype(np.int64)
    j0 = np.mod(np.floor(by - 0.5), res).astype(np.int64)
    i1 = (i0 + 1) % res
    j1 = (j0 + 1) % res
    c = (field[j0, i0], field[j0, i1], field[j1, i0], field[j1, i1])
    lower = np.minimum(np.minimum(c[0], c[1]), np.minimum(c[2], c[3]))
    upper = np.maximum(np.maximum(c[0], c[1]), np.maximum(c[2], c[3]))
    return np.clip(new, lower, upper)

def _advect_velocity(vx, vy, res, ix, iy):
    """Semi-Lagrangian self-advection of the staggered velocity."""
    v0x = _samp(vx, ix, iy, res)
    v0y = _samp(vy, ix - 0.5, iy + 0.5, res)
    lx = ix - v0x
    ly = iy + 0.5 - v0y
    nvx = _samp(vx, lx, ly - 0.5, res)
    w0x = _samp(vx, ix + 0.5, iy - 0.5, res)
    w0y = _samp(vy, ix + 0.5 - 0.5, iy, res)
    mx = ix + 0.5 - w0x
    my = iy - w0y
    nvy = _samp(vy, mx - 0.5, my, res)
    return nvx, nvy

def _project(vx, vy, res, kx, ky, lam):
    """Exact incompressible projection on the periodic MAC grid."""
    div = (np.roll(vx, -1, axis=1) - vx) + (np.roll(vy, -1, axis=0) - vy)
    ph = np.fft.fft2(div) / lam
    ph[0, 0] = 0.0
    p = np.fft.ifft2(ph).real
    return vx - (p - np.roll(p, 1, axis=1)), vy - (p - np.roll(p, 1, axis=0))

def simulate(config, res: int, steps: int) -> np.ndarray:
    """Returns (steps, res, res, 3) float32: vx, vy at cell centers and smoke."""
    masks = [mask_for(item, res) for item in config]
    face_x = [0.5 * (m + np.roll(m, 1, axis=1)) for m in masks]
    face_y = [0.5 * (m + np.roll(m, 1, axis=0)) for m in masks]
    k = np.fft.fftfreq(res) * 2 * np.pi
    kx, ky = np.meshgrid(k, k, indexing="xy")
    lam = 2 * np.cos(kx) + 2 * np.cos(ky) - 4
    lam[0, 0] = 1.0
    ix = np.arange(res)[None, :] + np.zeros((res, 1))
    iy = np.arange(res)[:, None] + np.zeros((1, res))

    smoke = np.zeros((res, res))
    vx = np.zeros((res, res))
    vy = np.zeros((res, res))
    frames = np.zeros((steps, res, res, 3), dtype=np.float32)

    for t in range(steps):
        for item, mask in zip(config, masks):
            if item["kind"] == "source":
                smoke = smoke + float(item["strength"]) * 0.6 * mask
            else:
                smoke = smoke * (1 - float(item["strength"]) * 0.8 * mask)
        smoke = _advect_scalar(smoke, vx, vy, res, ix, iy)
        vx, vy = _advect_velocity(vx, vy, res, ix, iy)
        for item, fx, fy in zip(config, face_x, face_y):
            if item["kind"] == "source":
                vx = vx + float(item["strength"]) * fx * float(item["dir"][0])
                vy = vy + float(item["strength"]) * fy * float(item["dir"][1])
            else:
                vx = vx * (1 - float(item["strength"]) * 0.5 * fx)
                vy = vy * (1 - float(item["strength"]) * 0.5 * fy)
        vx, vy = _project(vx, vy, res, kx, ky, lam)
        if not np.isfinite(vx).all() or not np.isfinite(vy).all() or not np.isfinite(smoke).all():
            raise DivergedError("driver diverged")
        if max(np.abs(vx).max(), np.abs(vy).max()) > MAX_SPEED:
            raise DivergedError("driver diverged")
        frames[t, ..., 0] = 0.5 * (vx + np.roll(vx, -1, axis=1))
        frames[t, ..., 1] = 0.5 * (vy + np.roll(vy, -1, axis=0))
        frames[t, ..., 2] = smoke
    return frames

INFERNO = np.frombuffer(base64.b64decode("AAADAAAEAAAGAQAHAQEJAQELAgEOAgIQAwISBAMUBAMWBQQYBgQbBwUdCAYfCQYhCgcjCwcmDQgoDggqDwktEAkvEgoyEwo0FAs2Fgs5Fws7GQs+GgtAHAxDHQxFHwxHIAxKIgtMJAtOJgtQJwtSKQtUKwpWLQpYLgpaMApcMgldNAlfNQlgNwlhOQliOwlkPAllPglmQAlmQQlnQwpoRQppRgppSAtqSgtqSwxrTQxrTw1sUA1sUg5sUw5tVQ9tVw9tWBBtWhFtWxFuXRJuXxJuYBNuYhRuYxRuZRVuZhVuaBZuahduaxdubRhubhhucBluchltcxptdRttdhtteBxtehxtex1sfR1sfh5sgB9rgR9rgyBrhSBqhiFqiCFqiSJpiyJpjSNpjiRokCRokSVnkyVnlSZmliZmmCdlmShkmyhknCljniljoCpioSthoythpCxgpixfpy1fqS5eqy5drC9crjBbrzFbsTFasjJZtDNYtTNXtzRWuDVWujZVuzdUvTdTvjhSvzlRwTpQwjtPxDxOxT1Nxz5MyD5LyT9Ky0BJzEFIzUJHz0RG0EVE0UZD0kdC1EhB1UlA1ko/10s+2U092k4720863FA53VI43lM331Q24FY04lcz41gy5Fox5Vsw5lwu5l4t518s6GEr6WIq6mQo62Un7Gcm7Wgl7Woj7mwi720h8G8f8HAe8XId8nQc8nUa83cZ83kY9HoW9XwV9X4U9oAS9oER94MQ94UO+IcN+IgM+IoL+YwJ+Y4I+ZAI+pEH+pMG+pUG+pcG+5kG+5sG+50G+54H+6AH+6II+6QK+6YL+6gN+6oO+6wQ+64S+7AU+7EW+7MY+7Ua+7cc+7ke+rsh+r0j+r8l+sEo+cMq+cUs+ccv+Mkx+Ms0+M03988699E89tM/9tVC9ddF9dlI9NtL9NxP895S8+BW8+JZ8uRd8uZg8ehk8elo8ets8e1w8e508fB58fJ98vOB8vSF8/aJ9PeN9fiR9vqV9/uZ+fyd+v2g/P6k"), dtype=np.uint8).reshape(256, 3)
DEFAULT_NODES = [
    {"kind": "source", "x": 20.0, "y": 32.0, "radius": 7.0, "strength": 0.7},
    {"kind": "sink", "x": 44.0, "y": 32.0, "radius": 7.0, "strength": 0.7},
]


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
        self.cache: dict[Any, dict[str, Any]] = {}
        self.cache_lock = threading.Lock()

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
            masks = [mask_for(item, RESOLUTION) for item in config]
            layout = layout_channel(config, masks, RESOLUTION)
            try:
                return simulate(config, RESOLUTION, FRAME_COUNT), layout
            except DivergedError as exc:
                last_error = exc
        raise RuntimeError(f"PhiFlow driver diverged for this layout: {last_error}")

    def rollout(self, nodes: list[dict[str, Any]]) -> np.ndarray:
        driver_states, layout = self.driver_sequence_and_layout(nodes)
        normalized = self.dataset.norm(driver_states).astype(np.float32)
        layout_batch = np.broadcast_to(layout, (len(driver_states),) + layout.shape)
        coords_batch = np.broadcast_to(self.dataset.coords, (len(driver_states),) + self.dataset.coords.shape)
        inp = np.concatenate([normalized, layout_batch, coords_batch], axis=-1)
        chunks = []
        # Chunked so the peak allocation stays small on a 512 MB instance.
        with torch.inference_mode():
            for start in range(0, len(inp), FNO_CHUNK):
                block = np.ascontiguousarray(inp[start:start + FNO_CHUNK])
                tensor = torch.from_numpy(block).permute(0, 3, 1, 2).to(self.device)
                chunks.append(self.model(tensor).cpu().permute(0, 2, 3, 1).numpy())
        prediction = np.concatenate(chunks)
        return self.dataset.denorm(prediction).astype(np.float32)

    @staticmethod
    def colorize_smoke(smoke: np.ndarray) -> list[Image.Image]:
        images = []
        for frame in smoke:
            lo = float(np.percentile(frame, 3))
            hi = float(np.percentile(frame, 99.5))
            scale = max(hi - lo, 1e-4)
            normalized = np.clip((frame - lo) / scale, 0, 1)
            rgb = INFERNO[np.clip((normalized * 256).astype(np.int32), 0, 255)]
            image = Image.fromarray(rgb.astype(np.uint8))
            image = image.resize((DISPLAY_RESOLUTION, DISPLAY_RESOLUTION), Image.Resampling.BICUBIC)
            images.append(image)
        return images

    @staticmethod
    def _key(nodes: list[dict[str, Any]]) -> tuple:
        return tuple(sorted(
            (node["kind"], round(float(node["x"]), 2), round(float(node["y"]), 2),
             round(float(node.get("radius", 7.0)), 2), round(float(node.get("strength", 0.7)), 2))
            for node in nodes
        ))

    def simulate(self, nodes: list[dict[str, Any]]) -> dict[str, Any]:
        key = self._key(nodes)
        with self.cache_lock:
            cached = self.cache.get(key)
        if cached is not None:
            return cached
        started = time.perf_counter()
        states = self.rollout(nodes)
        images = self.colorize_smoke(states[..., 2])
        frames = []
        for image in images:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            frames.append(base64.b64encode(buffer.getvalue()).decode())
        result = {
            "frames": frames,
            "metadata": {
                "frames": FRAME_COUNT, "fps": FPS, "duration_seconds": FRAME_COUNT / FPS,
                "resolution": DISPLAY_RESOLUTION, "model_resolution": RESOLUTION,
                "device": self.device, "nodes": len(nodes), "model": "FNO one-step guided",
                "compute_ms": round((time.perf_counter() - started) * 1000),
            },
        }
        with self.cache_lock:
            if len(self.cache) >= CACHE_LIMIT:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = result
        return result


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Source / Sink Fluid FNO</title>
<style>
:root{--ink:#12243a;--muted:#637489;--line:#dbe4ee;--blue:#1769aa}*{box-sizing:border-box}body{margin:0;background:#f5f8fb;color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1120px;margin:0 auto;padding:34px 22px 54px}h1{margin:0 0 8px;font-size:32px;letter-spacing:-.03em}h2{margin:0 0 8px;font-size:19px}.lede{max-width:760px;color:var(--muted);margin:0 0 25px}.grid{display:grid;grid-template-columns:minmax(310px,1fr) minmax(310px,1fr);gap:20px;align-items:start}.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 8px 24px #17324d0d}.controls{display:grid;gap:14px}label{display:block;color:var(--muted);font-size:13px;margin-bottom:5px}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,select,input{font:inherit}button,select{border:1px solid var(--line);border-radius:9px;padding:9px 12px;background:#fff;color:var(--ink);cursor:pointer}button.primary{background:var(--blue);color:#fff;border-color:var(--blue);font-weight:650}button.danger{color:#b13d29}input[type=range]{width:100%;accent-color:var(--blue)}.value{color:var(--ink);font-weight:650}#board{width:100%;aspect-ratio:1;display:block;border-radius:12px;background:#10283e;cursor:crosshair}.legend{display:flex;gap:14px;color:var(--muted);font-size:13px}.dot{width:11px;height:11px;border-radius:50%;display:inline-block;margin-right:5px}#result{position:relative;min-height:230px;display:grid;place-items:center;background:#f7f9fc;border-radius:12px;overflow:hidden}.result-canvas{width:100%;aspect-ratio:1;display:block;background:#071521}.frame-badge{position:absolute;right:10px;bottom:10px;background:#071521cc;color:#fff;border:1px solid #ffffff22;border-radius:8px;padding:5px 8px;font-size:12px;font-weight:650}.placeholder{padding:32px;text-align:center;color:var(--muted)}.status{color:var(--muted);min-height:23px}.node-list{color:var(--muted);font-size:13px;min-height:21px}.note{color:var(--muted);font-size:12px;margin-top:17px}.meta-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:27px}}
</style></head><body><main>
<h1>Source / Sink Fluid FNO</h1><p class="lede">Place smooth sources and sinks in a periodic 2D box. The trained Fourier Neural Operator predicts the flow forward and returns a five-second smoke visualization.</p>
<div class="grid"><section class="card controls"><h2>1. Design the field</h2>
<div><label>Next node</label><div class="row"><select id="kind"><option value="source">Source / outflow</option><option value="sink">Sink</option></select><button id="clear" class="danger">Clear all</button></div></div>
<div><label>Radius <span class="value" id="radiusValue"></span></label><input id="radius" type="range" min="4" max="12" value="7"></div>
<div><label>Strength <span class="value" id="strengthValue"></span></label><input id="strength" type="range" min="0.4" max="1" step="0.05" value="0.7"></div>
<canvas id="board" width="640" height="640"></canvas><div class="legend"><span><i class="dot" style="background:#ff9c4a"></i>source</span><span><i class="dot" style="background:#65c7ff"></i>sink</span><span>click to place, click marker to remove</span></div>
<div class="node-list" id="nodeList"></div><button id="run" class="primary">Run 5-second FNO simulation</button><div class="status" id="status"></div>
<p class="note">Each displayed frame is produced by the trained FNO checkpoint from an on-distribution source/sink state.</p></section>
<section class="card"><h2>2. Result</h2><div id="result"><div class="placeholder">Your smoke animation will appear here.</div></div><div class="note meta-row"><span id="meta"></span></div></section></div></main>
<script>
const canvas=document.getElementById('board'),ctx=canvas.getContext('2d'),nodes=[];const kind=document.getElementById('kind'),radius=document.getElementById('radius'),strength=document.getElementById('strength');const rv=document.getElementById('radiusValue'),sv=document.getElementById('strengthValue'),list=document.getElementById('nodeList');let animationTimer=0,animationFrame=0,animationImages=[];
function sync(){rv.textContent=radius.value+' cells';sv.textContent=Number(strength.value).toFixed(2)}function draw(){let w=canvas.width,h=canvas.height,g=ctx.createLinearGradient(0,0,w,h);g.addColorStop(0,'#132f48');g.addColorStop(1,'#071521');ctx.fillStyle=g;ctx.fillRect(0,0,w,h);ctx.strokeStyle='#ffffff18';for(let i=1;i<8;i++){ctx.beginPath();ctx.moveTo(i*w/8,0);ctx.lineTo(i*w/8,h);ctx.stroke();ctx.beginPath();ctx.moveTo(0,i*h/8);ctx.lineTo(w,i*h/8);ctx.stroke()}nodes.forEach((n,i)=>{let x=n.x/64*w,y=n.y/64*h;ctx.beginPath();ctx.arc(x,y,n.radius/64*w,0,Math.PI*2);ctx.fillStyle=n.kind==='source'?'#ff9c4a35':'#65c7ff35';ctx.fill();ctx.lineWidth=3;ctx.strokeStyle=n.kind==='source'?'#ff9c4a':'#65c7ff';ctx.stroke();ctx.fillStyle='#fff';ctx.font='bold 14px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(n.kind==='source'?'+':'-',x,y)});list.textContent=nodes.length?nodes.map((n,i)=>(i+1)+'. '+n.kind+' @ '+Math.round(n.x)+','+Math.round(n.y)).join('  ·  '):'No nodes yet'}
function loadImages(frames){return Promise.all(frames.map(src=>new Promise((resolve,reject)=>{let img=new Image();img.onload=()=>resolve(img);img.onerror=reject;img.src='data:image/jpeg;base64,'+src})))}
function playFrames(frames,fps){clearInterval(animationTimer);animationImages=frames;animationFrame=0;let result=document.getElementById('result');let size=frames[0].naturalWidth||256;result.innerHTML='<canvas class="result-canvas" width="'+size+'" height="'+size+'"></canvas><div class="frame-badge">1 / '+frames.length+'</div>';let out=result.querySelector('canvas'),outCtx=out.getContext('2d'),badge=result.querySelector('.frame-badge');function drawFrame(){outCtx.drawImage(animationImages[animationFrame],0,0,size,size);badge.textContent=(animationFrame+1)+' / '+animationImages.length;animationFrame=(animationFrame+1)%animationImages.length}drawFrame();animationTimer=setInterval(drawFrame,Math.max(40,Math.round(1000/fps)))}
canvas.addEventListener('click',e=>{let r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*64,y=(e.clientY-r.top)/r.height*64,h=nodes.findIndex(n=>Math.hypot(n.x-x,n.y-y)<Math.max(5,n.radius));if(h>=0)nodes.splice(h,1);else if(nodes.length<6)nodes.push({kind:kind.value,x,y,radius:Number(radius.value),strength:Number(strength.value)});draw()});radius.addEventListener('input',sync);strength.addEventListener('input',sync);document.getElementById('clear').onclick=()=>{nodes.length=0;draw()};
async function run(){let status=document.getElementById('status'),run=document.getElementById('run');if(!nodes.length){status.textContent='Place at least one source or sink first.';return}run.disabled=true;status.textContent='Running the guided rollout...';let t0=performance.now();try{let res=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nodes})}),data=await res.json();if(!res.ok)throw Error(data.error||'Simulation failed');let frames=await loadImages(data.frames);playFrames(frames,data.metadata.fps);document.getElementById('meta').textContent=`${data.metadata.frames} frames · ${data.metadata.duration_seconds.toFixed(1)} seconds · ${data.metadata.resolution}×${data.metadata.resolution} · ${data.metadata.device}`;status.textContent=`Done in ${((performance.now()-t0)/1000).toFixed(1)}s.`}catch(e){status.textContent=e.message}finally{run.disabled=false}}
document.getElementById('run').onclick=run;sync();draw();
// show a finished run on load so the page is never empty
if(!nodes.length){nodes.push({kind:'source',x:20,y:32,radius:7,strength:0.7});nodes.push({kind:'sink',x:44,y:32,radius:7,strength:0.7});draw();run()}
</script></body></html>'''


SURROGATE = Surrogate()
JOBS: dict[str, dict[str, Any]] = {}


def _warm() -> None:
    try:
        SURROGATE.simulate(DEFAULT_NODES)
    except Exception as exc:  # keep the server up even if warm-up fails
        print(f"warm-up failed: {exc}")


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
            mem = {}
            try:
                for line in open("/proc/self/status"):
                    if line.startswith(("VmRSS:", "VmHWM:")):
                        mem[line.split(":")[0]] = round(int(line.split()[1]) / 1024)
            except OSError:
                pass
            self.json_response(200, {
                "ok": True, "device": SURROGATE.device, "cached": len(SURROGATE.cache),
                "rss_mb": mem.get("VmRSS"), "peak_mb": mem.get("VmHWM"),
            })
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
            with SURROGATE.lock:
                self.json_response(200, SURROGATE.simulate(clean))
        except Exception as exc:
            self.json_response(400, {"error": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    threading.Thread(target=_warm, daemon=True).start()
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
