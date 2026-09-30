import numpy as np
from tqdm import tqdm
import sys
sys.path.append(".")
from tokenizer import BPETokenizer

t = BPETokenizer()
ids = []
with open("data/train.txt", encoding="utf-8") as f:
    for line in tqdm(f):
        ids.extend(t.encode(line.strip()))
        ids.append(t.eos_id)          # mark the end of each story

arr = np.array(ids, dtype=np.uint16)  # vocab < 65536, so uint16 is enough
n = int(len(arr) * 0.95)
arr[:n].tofile("data/train.bin")
arr[n:].tofile("data/val.bin")
print("Total tokens:", len(arr), "| train:", n, "| val:", len(arr) - n)