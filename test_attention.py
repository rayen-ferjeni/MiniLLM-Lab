import torch
from model.config import GPTConfig
from model.embeddings import Embeddings
from model.attention import CausalSelfAttention

cfg = GPTConfig()
emb = Embeddings(cfg).eval()
att = CausalSelfAttention(cfg).eval()

idx = torch.randint(0, cfg.vocab_size, (2, 10))    # 2 phrases de 10 tokens
x = emb(idx)
y, w = att(x, return_weights=True)
print("x:", x.shape, "| y:", y.shape, "| weights:", w.shape)

# Test 1: les poids de chaque ligne font 1
print("Somme des poids ~ 1:", torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1))))

# Test 2: causalité. Si je change le DERNIER token,
# les sorties des positions avant ne doivent pas changer.
idx2 = idx.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
y2 = att(emb(idx2))
print("Causal OK:", torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-6))