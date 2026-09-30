from datasets import load_dataset

# Small slice: 200k stories is enough 
ds = load_dataset("roneneldan/TinyStories", split="train[:200000]")

with open("data/train.txt", "w", encoding="utf-8") as f:
    for row in ds:
        f.write(row["text"].strip().replace("\n", " ") + "\n")

print("Stories saved:", len(ds))
