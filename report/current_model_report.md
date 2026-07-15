# Interactive Source/Sink Fluid Simulation with a Fourier Neural Operator

## Abstract

This project learns a fast surrogate for a two-dimensional source/sink fluid simulation. PhiFlow generates periodic 64x64 trajectories containing two velocity components and a smoke scalar. A Fourier Neural Operator (FNO) is trained to predict the next frame from the current state, a static source/sink layout, and spatial coordinates. The trained checkpoint is exposed through a browser application: a user places sources and sinks, chooses their radius and strength, and receives a 40-frame smoke GIF rendered at 8 frames per second.

The important distinction is that this is an autoregressive learned simulator, not a one-shot initial-vorticity-to-final-vorticity experiment. The browser demo uses the existing checkpoint and is intended for interactive exploration. It does not call PhiFlow on every request and it does not claim that the learned field is an exact numerical solution.

## 1. Current deliverable

The repository contains a working data generator, trained FNO checkpoint, rollout renderer, and browser application. The application is started with:

```text
MPLCONFIGDIR=.mplconfig .venv/bin/python app.py
```

The default interface is available at `http://127.0.0.1:8000`. Click the canvas to place source/outflow or sink nodes. Each node has a smooth radius and strength. The request is converted into a periodic layout map, rolled forward by the FNO for 40 frames, and encoded as a five-second GIF.

## 2. Problem formulation

The physical state at frame t is

```text
q_t(x,y) = [v_x(x,y,t), v_y(x,y,t), s(x,y,t)]
```

where v_x and v_y are the centered velocity components and s is smoke concentration. A sampled source/sink configuration is converted into a signed static layout field L(x,y): sources contribute positive smooth masks and sinks contribute negative smooth masks. The learned operator receives

```text
[normalized q_t, L, x, y] -> normalized q_(t+1)
```

The model is applied repeatedly, so a 40-frame sequence is an autoregressive rollout. The current repository stores 40 frames per run. The existing renderer uses 8 FPS, so the user-facing output lasts 5 seconds. This is a display duration; a calibrated physical seconds-per-frame is not specified in the current generator.

## 3. Data generation with PhiFlow

Each run uses a periodic square domain with resolution 64x64. The generator samples 1-3 sources and 1-2 sinks. Positions are sampled inside a margin from the periodic boundary, radii are sampled from 6-12 percent of the resolution, and strengths are sampled from 0.4-1.0. Each source also receives a random push direction in the saved configuration.

The PhiFlow update has four main parts:

1. Add source smoke and apply sink absorption.
2. Advect smoke with MacCormack advection.
3. Advect velocity with semi-Lagrangian advection.
4. Add source push, apply sink drag, and project the velocity to an incompressible field.

For each run the repository saves `fields` with shape `(40, 64, 64, 3)`, `layout` with shape `(64, 64, 1)`, and a JSON `config` containing the sampled nodes. The data folder contains 300 runs, or 12,000 stored frames. The run-level split uses 240 runs for training and 60 for testing, giving 9,360 and 2,340 one-step training examples respectively.

## 4. FNO model

The model is a compact 2D FNO with 6 input channels, 3 output channels, width 32, 12 retained Fourier modes, and four spectral layers. It contains 1,188,707 trainable parameters.

Each spectral layer performs an FFT, keeps the low-frequency modes, multiplies them by learned complex weights, transforms back to physical space, adds a 1x1 local convolution, and applies GELU except after the last layer. The local path preserves pointwise information while the spectral path gives every grid point a global communication route.

The model is resolution-aware through the coordinate channels and the Fourier representation, but the released checkpoint is trained and evaluated on the 64x64 setting. Running it at another resolution is an architectural possibility, not a claim that it has been validated there.

## 5. Training and evaluation

The training script uses an 80/20 split by complete run, avoiding frame leakage between train and test. Per-channel mean and standard deviation are calculated from the training runs and used to normalize states and targets. The loss is the mean per-sample relative L2 error. Adam, weight decay, and a step learning-rate schedule are configured in `train.py`; the best test checkpoint is saved to `checkpoints/best.pt`.

The web application reconstructs the same deterministic training split and normalization statistics at startup because the current checkpoint does not bundle those statistics. For a production release, model weights, normalization values, architecture parameters, data split seed, and training configuration should be saved together.

## 6. Errors and interpretation

The repository's most important error sources are autoregressive drift, high-frequency truncation, and coverage of the randomized source/sink distribution. A single-step model is trained with the ground-truth previous frame, while an interactive rollout feeds its own prediction back into the next step. Small one-step discrepancies can therefore accumulate.

The current input representation also omits source direction. The data generator samples and records a direction for each source, but the FNO receives only the aggregate signed scalar layout. The model cannot condition exactly on a user-selected direction with the current checkpoint. The current browser interface therefore exposes placement, radius, strength, and source/sink type only.

The output should be read as a fast learned visualization of the trained distribution. For scientific use, compare the FNO rollout with a PhiFlow reference trajectory for the same configuration and report one-step error, full-rollout error, smoke error, velocity error, and out-of-distribution behavior separately.

## 7. Drawbacks and next improvements

- **Teacher-forcing gap:** train with multi-step rollout loss or scheduled sampling so training resembles deployment.
- **Missing direction channels:** add source force-x and force-y maps, or include direction as two additional conditioning channels.
- **Normalization portability:** save normalization and configuration metadata inside the checkpoint artifact.
- **Limited data diversity:** add more runs, stronger and weaker forcing, varying radii, and layouts near the periodic boundary.
- **Spectral smoothing:** increase modes or use a multi-resolution architecture when sharp structures matter.
- **No physical constraint in the loss:** add divergence, conservation, or PhiFlow residual terms if the application requires physical fidelity.
- **No calibrated physical time:** define the PhiFlow timestep and expose it separately from the GIF frame rate.

## 8. Reproduction and deployment

Generate data with `generate_data.py`, train with `train.py`, render held-out rollouts with `evaluate_rollout.py`, and start the interactive app with `app.py`. A local deployment can bind to all interfaces with:

```text
MPLCONFIGDIR=.mplconfig .venv/bin/python app.py --host 0.0.0.0 --port 8000
```

For public hosting, package the repository with Python, PyTorch, NumPy, Matplotlib, Pillow, the model checkpoint, and the data files needed to reconstruct normalization. Add authentication and request limits before exposing the endpoint to untrusted users.

## References

1. Z. Li et al., "Fourier Neural Operator for Parametric Partial Differential Equations," ICLR 2021, arXiv:2010.08895.
2. PhiFlow documentation and source: https://tum-pbs.github.io/PhiFlow/.
3. Repository implementation: `generate_data.py`, `model.py`, `train.py`, `evaluate_rollout.py`, and `app.py`.
