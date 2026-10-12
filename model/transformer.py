import torch
import torch.nn as nn
import torch.nn.functional as F
from model.embeddings import Embeddings
from model.attention import CausalSelfAttention
from model.ffn import FFN
from model.moe import MoE

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = MoE(cfg) if cfg.use_moe else FFN(cfg)

    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:
            a, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=True)
            x = x + a
            x = x + self.ffn(self.ln2(x))
            return x, present
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = Embeddings(cfg)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # weight tying: la même matrice pour l'entrée (embedding) et la sortie (lm_head)
        self.lm_head.weight = self.emb.tok.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kvs=None, use_cache=False):
        start_pos = 0 if past_kvs is None else past_kvs[0][0].size(2)
        x = self.emb(idx, start_pos)

        presents = []
        for i, block in enumerate(self.blocks):
            if use_cache:
                past = None if past_kvs is None else past_kvs[i]
                x, present = block(x, past_kv=past, use_cache=True)
                presents.append(present)
            else:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.cfg.use_moe and self.training:
                aux = sum(b.ffn.aux_loss for b in self.blocks) / len(self.blocks)
                loss = loss + self.cfg.aux_weight * aux

        if use_cache:
            return logits, loss, presents
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())