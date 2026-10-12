import torch
import torch.nn.functional as F

def sample_next(logits, temperature=0.8, top_k=50, top_p=0.9):
    """logits: (1, vocab_size) -> id du prochain token, shape (1, 1)"""
    if temperature == 0:                                   # greedy
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None and top_k > 0:                    # top-k
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None and top_p < 1.0:                  # top-p
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = (cum - probs) > top_p                     # garde toujours le 1er token
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(model, idx, max_new_tokens=150, temperature=0.8, top_k=50, top_p=0.9, eos_id=None):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size:]          # on garde les 256 derniers tokens
        logits, _ = model(idx_cond)
        next_id = sample_next(logits[:, -1, :], temperature, top_k, top_p)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and next_id.item() == eos_id:
            break
    return idx
@torch.no_grad()
def generate_cached(model, idx, max_new_tokens=150, temperature=0.8, top_k=50, top_p=0.9, eos_id=None):
    model.eval()
    max_new = min(max_new_tokens, model.cfg.block_size - idx.size(1))   # limite: 256 positions
    logits, _, past = model(idx, use_cache=True)          # 1) prompt entier, une seule fois
    for _ in range(max_new):
        next_id = sample_next(logits[:, -1, :], temperature, top_k, top_p)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and next_id.item() == eos_id:
            break
        logits, _, past = model(next_id, past_kvs=past, use_cache=True)  # 2) un seul token
    return idx