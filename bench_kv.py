import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import torch
from model.config import GPTConfig
from model.transformer import GPT
from tokenizer.tokenizer import BPETokenizer
from generation.sampling import generate, generate_cached

device = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("checkpoints/best.pt", map_location=device)
model = GPT(GPTConfig(**ckpt["cfg"])).to(device)
model.load_state_dict(ckpt["model"])

tok = BPETokenizer()
idx = torch.tensor([tok.encode("Once upon a time, there was a little")], device=device)
N = 200   # prompt (~9 tokens) + 200 < 256

def timed(fn):
    if device == "cuda": torch.cuda.synchronize()
    t = time.time(); out = fn()
    if device == "cuda": torch.cuda.synchronize()
    return out, time.time() - t

generate(model, idx, 10, temperature=0); generate_cached(model, idx, 10, temperature=0)  # échauffement

out1, t1 = timed(lambda: generate(model, idx, N, temperature=0))
out2, t2 = timed(lambda: generate_cached(model, idx, N, temperature=0))

print(f"device: {device}")
print(f"Sans cache : {t1:.2f}s | {N/t1:,.0f} tokens/sec")
print(f"Avec cache : {t2:.2f}s | {N/t2:,.0f} tokens/sec")
print(f"Speedup    : x{t1/t2:.1f}")
print("Même texte :", out1.tolist() == out2.tolist())