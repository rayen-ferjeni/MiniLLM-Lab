import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, n_embd, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_expert = cfg.n_expert
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.n_embd, cfg.n_expert, bias=False)
        self.experts = nn.ModuleList(
            [Expert(cfg.n_embd, cfg.expert_hidden, cfg.dropout) for _ in range(cfg.n_expert)]
        )
        self.aux_loss = None       # loss d'équilibrage (pour le training)
        self.last_counts = None    # combien de tokens par expert (pour les stats)

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)                                  # (N, C), N = B*T tokens

        probs = F.softmax(self.router(x_flat), dim=-1)             # (N, E)
        top_p, top_i = torch.topk(probs, self.top_k, dim=-1)       # (N, k)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)            # les k poids somment à 1

        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = torch.where(top_i == e)              # quels tokens vont vers l'expert e
            if token_idx.numel() == 0:
                continue
            y = expert(x_flat[token_idx])
            out.index_add_(0, token_idx, y * top_p[token_idx, slot].unsqueeze(-1))

        # Loss d'équilibrage: vaut 1.0 si tous les experts reçoivent autant de tokens
        assigned = F.one_hot(top_i, self.n_expert).sum(dim=1).float()   # (N, E)
        f = assigned.mean(dim=0) / self.top_k      # part des tokens envoyée à chaque expert
        P = probs.mean(dim=0)                      # probabilité moyenne donnée par le router
        self.aux_loss = self.n_expert * torch.sum(f * P)
        self.last_counts = assigned.sum(dim=0).detach()

        return out.reshape(B, T, C)