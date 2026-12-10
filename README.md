---
title: Source Sink Fluid FNO
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Source/Sink Fluid FNO

Learn the time-evolution operator of a 2D fluid driven by randomized
sources and sinks. Simulation: PhiFlow (periodic box, soft forcing regions,
no solid obstacles). Model: FNO2d, per Li et al. 2020.

## Files
- `app.py`            - the demo: numpy MAC driver + FNO forward, HTTP server, 40 JPEG frames
- `model.py`          - FNO2d and the dataset used to train it
- `generate_data.py`  - randomized PhiFlow simulations -> `data/run_XXXX.npz` (training data)
- `train.py`          - training loop, saves `checkpoints/best.pt`
- `test_demo.py`      - property tests and mutation checks for the demo (see below)

## Verified working (in a sandbox, CPU, dummy data)
- 3 runs x 12 steps x 32x32 generated in 15s
- dataset -> model forward -> gradient step: loss decreases
- train.py 2-epoch smoke test: runs, checkpoints save
- rollout evaluation renders videos

## Running it
```
pip install torch numpy pillow        # the app needs nothing else
python app.py                         # interactive demo on http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000`, choose source/outflow or sink, click the canvas,
and run the 40-frame rollout. The driver runs in numpy and the FNO makes the
one-step prediction on each state, so a run takes about half a second on one
CPU core. Frames are 256x256 JPEG at 8 FPS.

Retraining from scratch (needs phiflow and matplotlib):
```
pip install phiflow matplotlib
python generate_data.py --runs 500 --steps 40 --res 64        # hours, run overnight
python train.py --data "data/*.npz" --epochs 200 --batch 32   # ~1h on any GPU
```

## Tests
`python test_demo.py` runs seven property checks (PhiFlow agreement, determinism,
chunk invariance, cache isolation, peak memory, metadata, boot) and then breaks
the code four ways to confirm each check catches its own bug. The PhiFlow
agreement check needs phiflow installed; `SKIP_PHIFLOW=1` skips it.

For a LAN deployment, bind to all interfaces:

```
MPLCONFIGDIR=.mplconfig .venv/bin/python app.py --host 0.0.0.0 --port 8000
```

## Deploying live

The app needs only `app.py`, `model.py`, `generate_data.py`, and
`checkpoints/` (`best.pt` + `norm_stats.json`) — not the `data/` directory.
Normalization stats are baked into `checkpoints/norm_stats.json`.

Recommended host: **Hugging Face Spaces** (free CPU, Docker SDK):

1. Create a Space at huggingface.co/new-space, SDK = Docker, hardware = CPU basic.
2. Push this repo to the Space:
   ```
   git remote add space https://huggingface.co/spaces/<user>/<space>
   git push space main
   ```
3. The included `Dockerfile` serves on port 7860, which Spaces expects.

The same Dockerfile works on Render, Railway, or Fly.io (they inject `$PORT`,
which the container honors). Vercel is not suitable: its Python runtime is
serverless with a 250MB bundle limit, far below torch + phiflow.

The current-model report is in `report/current_model_report.md` and
`output/pdf/source_sink_fluid_fno_report.pdf`. The original notebook and report
describe a different one-shot Navier-Stokes experiment; the rewritten report is
about this repository's PhiFlow-generated source/sink FNO.

## Known limitation (by design, v1)
Trained on single-step prediction; expect rollout drift after ~10 steps.
Fix later with the pushforward trick. Do not fix it this week.
