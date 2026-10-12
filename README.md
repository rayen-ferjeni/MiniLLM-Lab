# MiniLLM Lab

Mini GPT (decoder-only Transformer) built from scratch with PyTorch.

## Progress
- [x] BPE tokenizer (vocab 4096, TinyStories)
- [x] Embeddings + causal self-attention
- [x] GPT model (4.26M params) + training loop
- [x] First CPU run: val loss 8.34 -> 3.15 (ppl 23.2)
- [x] Text generation (greedy, temperature, top-k, top-p)
- [ ] KV cache
- [ ] Mixture-of-Experts (router + load balancing)
- [ ] C++ inference engine

## Run
    pip install torch tokenizers datasets numpy matplotlib tqdm
    python data/download.py
    python tokenizer/train_tokenizer.py
    python data/prepare.py
    python train.py
