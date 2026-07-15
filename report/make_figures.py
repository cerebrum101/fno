"""Generate report figures with the repository's PyTorch environment."""
from pathlib import Path
import glob
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import FluidDataset, FNO2d, split_by_run

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "output" / "pdf" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(str(ROOT / "data" / "*.npz")))
train_files, test_files = split_by_run(str(ROOT / "data" / "*.npz"))
ds = FluidDataset(train_files)
model = FNO2d(width=32, modes=12)
model.load_state_dict(torch.load(ROOT / "checkpoints" / "best.pt", map_location="cpu"))
model.eval()

d = np.load(files[0])
fields, layout = d["fields"], d["layout"][..., 0]
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1))
for a, arr, title, cmap in zip(ax, [layout, fields[0,...,2], fields[20,...,2], fields[-1,...,2]], ["source / sink layout", "smoke t=0", "smoke t=20", "smoke t=39"], ["coolwarm", "inferno", "inferno", "inferno"]):
    a.imshow(arr, origin="lower", cmap=cmap)
    a.set_title(title, fontsize=9)
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(ASSETS / "dataset_overview.png", dpi=180, bbox_inches="tight"); plt.close(fig)

d = np.load(test_files[0])
truth = d["fields"]
state = torch.from_numpy(ds.norm(truth[0])).permute(2, 0, 1)
lay = torch.from_numpy(d["layout"]).permute(2, 0, 1)
coords = torch.from_numpy(ds.coords).permute(2, 0, 1)
preds = [truth[0]]
with torch.inference_mode():
    for _ in range(len(truth)-1):
        state = model(torch.cat([state, lay, coords], dim=0)[None])[0].cpu()
        preds.append(ds.denorm(state.permute(1, 2, 0).numpy()).astype(np.float32))
pred = np.stack(preds)
fig, ax = plt.subplots(2, 3, figsize=(8.4, 5.3))
for j, t in enumerate([0,20,39]):
    ax[0,j].imshow(truth[t,...,2], origin="lower", cmap="inferno"); ax[0,j].set_title(f"PhiFlow smoke t={t}", fontsize=9)
    ax[1,j].imshow(pred[t,...,2], origin="lower", cmap="inferno"); ax[1,j].set_title(f"FNO smoke t={t}", fontsize=9)
    for a in (ax[0,j],ax[1,j]): a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(ASSETS / "rollout_comparison.png", dpi=180, bbox_inches="tight"); plt.close(fig)
print(ASSETS)
