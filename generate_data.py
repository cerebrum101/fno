"""
generate_data.py -- Randomized source/sink fluid simulations for FNO training.

Each run: a periodic 2D box with 1-3 sources and 1-2 sinks at random
positions/strengths. Sources inject smoke and push fluid in a random direction;
sinks absorb smoke and drag velocity down. We record velocity (2ch), smoke (1ch)
and a static source/sink layout channel every step.

Output per run (saved as data/run_XXXX.npz):
    fields : float32 (T, RES, RES, 3)   -- vx, vy, smoke  per frame
    layout : float32 (RES, RES, 1)      -- signed source/sink mask (static)
    config : json string of the sampled setup

Usage:
    python generate_data.py --runs 5 --steps 20 --res 32          # dummy test
    python generate_data.py --runs 500 --steps 40 --res 64        # the real thing
"""

import argparse
import json
import os
import time

import numpy as np
from phi.flow import *
from phiml.math._optimize import Diverged


def make_grids(res):
    kw = dict(x=res, y=res, bounds=Box(x=res, y=res))
    smoke = CenteredGrid(0, extrapolation.PERIODIC, **kw)
    velocity = StaggeredGrid(0, extrapolation.PERIODIC, **kw)
    return smoke, velocity, kw


def sample_config(res, rng):
    """Random source/sink layout. Sources push+inject, sinks drag+absorb."""
    n_src = rng.integers(1, 4)      # 1..3
    n_sink = rng.integers(1, 3)     # 1..2
    margin = res * 0.15
    items = []
    for kind, n in (("source", n_src), ("sink", n_sink)):
        for _ in range(n):
            angle = rng.uniform(0, 2 * np.pi)
            items.append(dict(
                kind=kind,
                x=float(rng.uniform(margin, res - margin)),
                y=float(rng.uniform(margin, res - margin)),
                radius=float(rng.uniform(res * 0.06, res * 0.12)),
                strength=float(rng.uniform(0.4, 1.0)),
                # push direction only matters for sources
                dir=(float(np.cos(angle)), float(np.sin(angle))),
            ))
    return items


def build_masks(config, kw):
    """Per-item smooth spherical masks + a single signed layout channel."""
    masks = []
    for item in config:
        geom = Sphere(center=tensor((item["x"], item["y"]),
                                    channel(vector="x,y")),
                      radius=item["radius"])
        masks.append(CenteredGrid(geom, extrapolation.PERIODIC, **kw))
    return masks


def layout_channel(config, masks):
    """Static signed map: +strength at sources, -strength at sinks."""
    total = None
    for item, mask in zip(config, masks):
        sign = 1.0 if item["kind"] == "source" else -1.0
        term = sign * item["strength"] * mask
        total = term if total is None else total + term
    return total.values.numpy("y,x")[..., None].astype(np.float32)


def simulate(config, masks, kw, steps, res):
    smoke, velocity, _ = make_grids(res)
    frames = np.zeros((steps, res, res, 3), dtype=np.float32)
    solve = Solve(rank_deficiency=1, rel_tol=1e-3, abs_tol=1e-3)  # tolerant + periodic-safe

    for t in range(steps):
        # --- smoke: inject at sources, absorb at sinks, advect ---
        for item, mask in zip(config, masks):
            if item["kind"] == "source":
                smoke = smoke + item["strength"] * 0.6 * mask
            else:
                smoke = smoke * (1 - item["strength"] * 0.8 * mask)
        smoke = advect.mac_cormack(smoke, velocity, dt=1)

        # --- velocity: push at sources, drag at sinks, project ---
        velocity = advect.semi_lagrangian(velocity, velocity, dt=1)
        for item, mask in zip(config, masks):
            if item["kind"] == "source":
                force = (item["strength"] * mask) * item["dir"]
                velocity = velocity + force @ velocity
            else:
                drag = (item["strength"] * 0.5 * mask) @ velocity
                velocity = velocity * (1 - drag)
        velocity, _ = fluid.make_incompressible(velocity, (), solve)

        v = velocity.at_centers().values.numpy("y,x,vector")     # (res,res,2)
        s = smoke.values.numpy("y,x")[..., None]                  # (res,res,1)
        frames[t] = np.concatenate([v, s], axis=-1)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--out", type=str, default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0,
                    help="resume from this run index (0-based)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip runs whose .npz already exists")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    saved = 0

    for i in range(args.start, args.runs):
        path = os.path.join(args.out, f"run_{i:04d}.npz")
        if args.skip_existing and os.path.exists(path):
            print(f"[{i+1}/{args.runs}] skip existing {path}")
            saved += 1
            continue

        for attempt in range(8):
            config = sample_config(args.res, rng)
            _, _, kw = make_grids(args.res)
            masks = build_masks(config, kw)
            layout = layout_channel(config, masks)
            try:
                frames = simulate(config, masks, kw, args.steps, args.res)
                break
            except Diverged:
                print(f"[{i+1}/{args.runs}] diverged (attempt {attempt+1}/8), resampling...")
        else:
            print(f"[{i+1}/{args.runs}] gave up after 8 attempts, stopping.")
            break

        np.savez_compressed(path, fields=frames, layout=layout,
                            config=json.dumps(config))
        saved += 1
        el = time.time() - t0
        print(f"[{i+1}/{args.runs}] saved {path}  "
              f"(smoke max {frames[...,2].max():.2f}, "
              f"|v| max {np.abs(frames[...,:2]).max():.2f})  "
              f"elapsed {el:.0f}s")

    print(f"Done. {saved} runs in {time.time()-t0:.0f}s -> {args.out}/")


if __name__ == "__main__":
    main()
