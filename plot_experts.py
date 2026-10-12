import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model.config import GPTConfig
from model.transformer import GPT

device = "cuda" if torch.cuda.is_available() else "cpu"
val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
torch.manual_seed(0)

def get_batch(cfg, batch_size=32):
    ix = torch.randint(len(val_data) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(val_data[i : i + cfg.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(val_data[i + 1 : i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def usage(name, n_batches=20):
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location=device)
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    totals = [torch.zeros(cfg.n_expert, device=device) for _ in range(cfg.n_layer)]
    for _ in range(n_batches):
        x, y = get_batch(cfg)
        model(x, y)
        for i, b in enumerate(model.blocks):
            totals[i] += b.ffn.last_counts
    return [(t / t.sum()).cpu().numpy() * 100 for t in totals], cfg

runs = [("moe", "avec équilibrage"), ("moe_aux0", "sans équilibrage")]
results = {}
for name, label in runs:
    results[name], cfg = usage(name)
    print(f"\n{label}:")
    for l, s in enumerate(results[name]):
        print(f"  couche {l}: min {s.min():.1f}% | max {s.max():.1f}% | " + " ".join(f"{v:.0f}" for v in s))

fig, axes = plt.subplots(1, cfg.n_layer, figsize=(4 * cfg.n_layer, 3.8), sharey=True)
width = 0.4
for l in range(cfg.n_layer):
    for k, (name, label) in enumerate(runs):
        axes[l].bar(np.arange(cfg.n_expert) + (k - 0.5) * width, results[name][l], width, label=label)
    axes[l].axhline(100 / cfg.n_expert, color="gray", ls="--", lw=1)
    axes[l].set_title(f"Couche {l}")
    axes[l].set_xlabel("expert")
axes[0].set_ylabel("% des tokens (idéal 12.5%)")
axes[0].legend()
plt.tight_layout()
plt.savefig("checkpoints/expert_usage.png", dpi=130)
print("\nOK: checkpoints/expert_usage.png")