import sys
sys.stdout.reconfigure(encoding="utf-8")
import torch
from model.config import GPTConfig
from model.transformer import GPT

for use_moe in (False, True):
    cfg = GPTConfig(use_moe=use_moe)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (4, 32))
    targets = torch.randint(0, cfg.vocab_size, (4, 32))
    logits, loss = model(idx, targets)

    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
    l2, _ = model(idx2)
    ok = torch.allclose(logits[:, :-1], l2[:, :-1], atol=1e-4)
    print(f"{'MoE  ' if use_moe else 'Dense'} | params {model.num_params()/1e6:.2f}M | loss {loss.item():.3f} | Causal OK: {ok}")