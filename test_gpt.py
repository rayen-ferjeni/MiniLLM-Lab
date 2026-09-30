import math
import torch
from model.config import GPTConfig
from model.transformer import GPT

cfg = GPTConfig()
model = GPT(cfg).eval()
print(f"Paramètres: {model.num_params()/1e6:.2f}M")

idx = torch.randint(0, cfg.vocab_size, (4, 32))
targets = torch.randint(0, cfg.vocab_size, (4, 32))
logits, loss = model(idx, targets)
print("logits:", logits.shape)
print(f"loss initiale: {loss.item():.3f} | attendue ~ ln(vocab) = {math.log(cfg.vocab_size):.3f}")

# Causalité sur tout le modèle
idx2 = idx.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
l2, _ = model(idx2)
print("Causal OK:", torch.allclose(logits[:, :-1], l2[:, :-1], atol=1e-5))