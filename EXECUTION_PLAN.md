# Source/Sink Fluid FNO - 12-hour execution plan

## Initial plan

1. Audit the notebook, report, repository, checkpoint, data schema, and existing videos.
2. Reconcile the requested product with the actual model and document mismatches.
3. Build a small interactive web demo around the existing checkpoint: place sources and sinks, run a 40-frame rollout, return a five-second GIF.
4. Rewrite the report around the PhiFlow -> dataset -> FNO pipeline, including method, data, training, errors, limitations, and deployment.
5. Verify the app, checkpoint loading, output GIF, report rendering, and reproduction commands.

## Professional risk assessment

### Critical bottlenecks

- **The attached report is about a different experiment.** It describes a one-shot initial-vorticity-to-final-vorticity Navier-Stokes task. The repository model instead predicts `(vx, vy, smoke)_{t+1}` from the current state, a static source/sink layout, and coordinates. The rewrite must be based on the repository.
- **The current checkpoint is not yet numerically strong.** The measured held-out mean one-step relative L2 is approximately `0.905`. A 40-frame autoregressive rollout over ten held-out runs is approximately `0.983` overall relative error and `0.954` on smoke. A polished UI cannot be presented as a validated high-accuracy simulator.
- **The model does not receive source direction.** Data generation samples a direction for each source, but the model input contains only one signed scalar layout channel. Interactive direction controls would therefore not be represented faithfully by the checkpoint. The MVP uses source/sink placement and strength; directional input is a retraining item.
- **The repository does not persist normalization statistics.** The app must reconstruct training statistics from the same deterministic run split. A future checkpoint should save model metadata and normalization stats together.
- **“Five seconds” is a presentation duration, not a calibrated physical time.** The stored trajectories have 40 frames and the existing renderer uses 8 FPS. The app will describe the output as a five-second, 40-frame visualization unless a physical timestep is explicitly defined.
- **Public hosting is external-state dependent.** A local, runnable web app can be delivered in this task. A public URL requires a hosting account, repository access, and deployment credentials, which are not available in the workspace.

## Final plan for the 12-hour window

### Hour 0-1: audit and freeze the contract

- Record the data schema, model architecture, split, checkpoint compatibility, and measured baseline metrics.
- Define MVP behavior: periodic 64x64 domain, up to six placed nodes, source/sink strength and radius, 40 frames at 8 FPS, smoke GIF output.

### Hours 1-4: implement the web MVP

- Add a dependency-light Python HTTP server and browser UI.
- Load `checkpoints/best.pt` once at startup.
- Rebuild training normalization from the repository’s deterministic 80/20 run split.
- Convert browser placements into smooth periodic layout masks, create a documented warm-start state, run autoregressive FNO inference, and encode the smoke field as GIF.
- Add validation, limits, loading state, reset, and health endpoint.

### Hours 4-6: verify the app

- Start the server locally.
- Exercise health, valid simulation, malformed payload, node limits, and GIF decoding.
- Confirm a 40-frame, 5-second output and record CPU latency.
- Update the README with run instructions and deployment notes.

### Hours 6-9: rewrite the report

- Generate data-specific figures from the actual dataset and checkpoint.
- Write the current pipeline, PhiFlow operations, dataset construction, FNO architecture, training setup, evaluation, errors, limitations, and roadmap.
- Include measured metrics and explicitly distinguish current demo quality from a production simulator.

### Hours 9-11: render and inspect the report

- Build a polished PDF and keep a source Markdown file.
- Render the PDF to page images and inspect page breaks, figure legibility, typography, and footers.
- Fix any layout defects.

### Hour 11-12: final verification and handoff

- Run syntax checks and a smoke test.
- Ensure the report commands match the repository.
- Hand off exact files, run commands, known limitations, and the next retraining priorities.

## Retraining path after the MVP

1. Add source direction as two additional input channels, or replace the scalar layout with source/sink force-vector channels.
2. Save mean/std, architecture parameters, data split seed, and training configuration inside the checkpoint artifact.
3. Train with scheduled or multi-step rollout loss, not only single-step teacher forcing.
4. Evaluate separately on one-step, 40-step rollout, smoke, velocity, and out-of-distribution layouts.
5. Add a PhiFlow reference mode for side-by-side truth comparison and use it to gate release quality.
