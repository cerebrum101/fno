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
- `generate_data.py` - randomized simulations -> `data/run_XXXX.npz`
- `visualize.py`     - render raw runs to mp4 (ALWAYS eyeball before training)
- `model.py`         - FluidDataset (state+layout+coords -> next state), FNO2d
- `train.py`         - training loop, saves `checkpoints/best.pt`
- `evaluate_rollout.py` - autoregressive rollout video: truth vs prediction vs error
- `app.py` - interactive browser demo: place sources/sinks and render a 5-second GIF

## Verified working (in a sandbox, CPU, dummy data)
- 3 runs x 12 steps x 32x32 generated in 15s
- dataset -> model forward -> gradient step: loss decreases
- train.py 2-epoch smoke test: runs, checkpoints save
- rollout evaluation renders videos

## The real sequence
```
pip install phiflow torch matplotlib   # plus ffmpeg on the system
python generate_data.py --runs 500 --steps 40 --res 64        # hours, run overnight
python visualize.py "data/*.npz" --max 5                      # EYEBALL CHECK
python train.py --data "data/*.npz" --epochs 200 --batch 32   # ~1h on any GPU
python evaluate_rollout.py                                    # the payoff videos
MPLCONFIGDIR=.mplconfig .venv/bin/python app.py                # interactive web demo
```

Open `http://127.0.0.1:8000`, choose source/outflow or sink, click the canvas,
and run the 40-frame FNO rollout. The app uses the existing checkpoint as-is
and returns a 64x64 GIF at 8 FPS. For a LAN deployment, bind to all interfaces:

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
