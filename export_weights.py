import struct
import numpy as np
import torch
from model.config import GPTConfig
from model.transformer import GPT
from tokenizer.tokenizer import BPETokenizer

ckpt = torch.load("checkpoints/dense.pt", map_location="cpu")
cfg = GPTConfig(**ckpt["cfg"])
assert not cfg.use_moe, "on exporte le modèle dense"
model = GPT(cfg)
model.load_state_dict(ckpt["model"])
model.eval()
sd = model.state_dict()

# ordre fixe: le C++ lira les tenseurs dans cet ordre
order = ["emb.tok.weight", "emb.pos.weight"]
for i in range(cfg.n_layer):
    p = f"blocks.{i}."
    order += [p + "ln1.weight", p + "ln1.bias",
              p + "attn.qkv.weight", p + "attn.proj.weight",
              p + "ln2.weight", p + "ln2.bias",
              p + "ffn.net.0.weight", p + "ffn.net.2.weight"]
order += ["ln_f.weight", "ln_f.bias"]          # lm_head = emb.tok (weight tying)

total = 0
with open("checkpoints/model_dense.bin", "wb") as f:
    f.write(struct.pack("5i", cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd))
    for name in order:
        arr = np.ascontiguousarray(sd[name].numpy().astype(np.float32))
        f.write(arr.tobytes())
        total += arr.size
print(f"floats écrits: {total:,} | paramètres du modèle: {model.num_params():,}")
assert total == model.num_params()

# référence: logits du dernier token pour un prompt donné
tok = BPETokenizer()
ids = tok.encode("Once upon a time, there was a little")
with torch.no_grad():
    logits, _ = model(torch.tensor([ids]))
last = logits[0, -1].numpy().astype(np.float32)
with open("checkpoints/reference.bin", "wb") as f:
    f.write(struct.pack("i", len(ids)))
    f.write(struct.pack(f"{len(ids)}i", *ids))
    f.write(last.tobytes())
print("prompt:", len(ids), "tokens | token prédit:", int(last.argmax()), repr(tok.decode([int(last.argmax())])))