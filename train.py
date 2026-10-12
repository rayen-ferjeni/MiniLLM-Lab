import os, sys, time, math, csv
import numpy as np
import torch
from model.config import GPTConfig
from model.transformer import GPT

mode = sys.argv[1] if len(sys.argv) > 1 else "dense"      # "dense" ou "moe"
assert mode in ("dense", "moe"), "usage: python train.py [dense|moe]"

# ---------- réglages ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
aux_w = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
tag = mode if (mode == "dense" or aux_w == 0.01) else f"moe_aux{aux_w:g}"
cfg = GPTConfig(use_moe=(mode == "moe"), aux_weight=aux_w)
if device == "cuda":
    batch_size, max_iters = 64, 5000
else:                               # CPU: version réduite pour tester
    batch_size, max_iters = 16, 1000

max_lr, min_lr = 1e-3, 1e-4
warmup_iters = 100
eval_every, eval_batches = 250, 20
grad_clip = 1.0
print(f"mode: {mode} | device: {device} | batch: {batch_size} | iters: {max_iters}")

# ---------- données ----------
train_data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + cfg.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + cfg.block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

# ---------- modèle ----------
model = GPT(cfg).to(device)
print(f"paramètres: {model.num_params()/1e6:.2f}M")
optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

def get_lr(it):
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    progress = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(split)
            _, loss = model(x, y)          # en mode eval: loss pure, sans loss d'équilibrage
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

@torch.no_grad()
def expert_usage():
    """Part des tokens reçue par chaque expert, pour chaque couche (idéal: 12.5%)"""
    model.eval()
    x, y = get_batch("val")
    model(x, y)
    model.train()
    return [(b.ffn.last_counts / b.ffn.last_counts.sum()).tolist() for b in model.blocks]

# ---------- boucle ----------
os.makedirs("checkpoints", exist_ok=True)
ckpt_path = f"checkpoints/{mode}.pt"
log = []
best_val = float("inf")
model.train()
t0 = time.time()

for it in range(max_iters + 1):
    lr = get_lr(it)
    for g in optimizer.param_groups:
        g["lr"] = lr

    if it % eval_every == 0:
        l = estimate_loss()
        dt = time.time() - t0
        print(f"iter {it:5d} | train {l['train']:.3f} | val {l['val']:.3f} "
              f"| ppl {math.exp(l['val']):.1f} | lr {lr:.2e} | {dt:.0f}s", flush=True)
        if mode == "moe":
            u = expert_usage()
            print("   part des experts (min-max par couche, idéal 12.5%): " +
                  " | ".join(f"L{i} {min(r)*100:.0f}-{max(r)*100:.0f}%" for i, r in enumerate(u)), flush=True)
        log.append((it, l["train"], l["val"]))
        if l["val"] < best_val:
            best_val = l["val"]
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_path)
        if it == max_iters:
            break

    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

# ---------- vitesse + courbe ----------
total_tokens = max_iters * batch_size * cfg.block_size
print(f"tokens/sec (moyenne): {total_tokens / (time.time() - t0):,.0f}")
if device == "cuda":
    print(f"mémoire GPU max: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

with open(f"checkpoints/log_{mode}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iter", "train_loss", "val_loss"])
    w.writerows(log)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
its, tr, va = zip(*log)
plt.plot(its, tr, label="train")
plt.plot(its, va, label="val")
plt.xlabel("iteration"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=0.3)
plt.savefig(f"checkpoints/loss_{mode}.png", dpi=120)
print(f"Courbe sauvegardée: checkpoints/loss_{mode}.png")