import sys
sys.stdout.reconfigure(encoding="utf-8")
import torch
from model.config import GPTConfig
from model.transformer import GPT
from tokenizer.tokenizer import BPETokenizer
from generation.sampling import generate

device = "cuda" if torch.cuda.is_available() else "cpu"
name = sys.argv[1] if len(sys.argv) > 1 else "dense"
ckpt = torch.load(f"checkpoints/{name}.pt", map_location=device)
cfg = GPTConfig(**ckpt["cfg"])
model = GPT(cfg).to(device)
model.load_state_dict(ckpt["model"])

tok = BPETokenizer()
prompt = "Once upon a time, there was a little"
idx = torch.tensor([tok.encode(prompt)], device=device)

settings = [
    ("Greedy (temp 0)",        dict(temperature=0)),
    ("Temp 0.5",               dict(temperature=0.5, top_k=50, top_p=0.9)),
    ("Temp 0.8",               dict(temperature=0.8, top_k=50, top_p=0.9)),
    ("Temp 1.2 (très libre)",  dict(temperature=1.2, top_k=None, top_p=1.0)),
]

torch.manual_seed(42)
for name, kw in settings:
    out = generate(model, idx, max_new_tokens=100, eos_id=tok.eos_id, **kw)
    print(f"\n=== {name} ===")
    print(tok.decode(out[0].tolist()))