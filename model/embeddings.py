import torch
import torch.nn as nn

class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token -> vecteur
        self.pos = nn.Embedding(cfg.block_size, cfg.n_embd)   # position -> vecteur
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, idx, start_pos=0):                      # idx: (B, T)
        T = idx.shape[1]
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        return self.drop(self.tok(idx) + self.pos(pos))       # (B, T, n_embd)