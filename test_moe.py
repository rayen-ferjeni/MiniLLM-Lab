import sys
sys.stdout.reconfigure(encoding="utf-8")
import torch
from model.config import GPTConfig
from model.moe import MoE
from model.ffn import FFN

cfg = GPTConfig(use_moe=True)
moe = MoE(cfg).eval()
ffn = FFN(cfg)

x = torch.randn(4, 32, cfg.n_embd)
y = moe(x)
print("shape:", x.shape, "->", y.shape)

n = lambda m: sum(p.numel() for p in m.parameters())
active = n(moe.router) + cfg.top_k * n(moe.experts[0])
print(f"FFN dense: {n(ffn):,} | MoE total: {n(moe):,} | MoE actifs/token: {active:,}")

print("tokens par expert:", moe.last_counts.int().tolist(), "(somme =", int(moe.last_counts.sum()), "= 128 tokens x 2)")
print(f"aux_loss: {moe.aux_loss.item():.3f} (≈ 1.0 si équilibré)")

# Vérification à la main du token 0
xf = x.reshape(-1, cfg.n_embd)
p = torch.softmax(moe.router(xf[0]), dim=-1)
w, i = torch.topk(p, cfg.top_k)
w = w / w.sum()
manual = sum(wj * moe.experts[int(ij)](xf[0:1])[0] for wj, ij in zip(w, i))
print("Token 0 correct:", torch.allclose(manual, y.reshape(-1, cfg.n_embd)[0], atol=1e-5))