import sys
sys.stdout.reconfigure(encoding="utf-8")
from tokenizers import Tokenizer

class BPETokenizer:
    def __init__(self, path="tokenizer/tokenizer.json"):
        self.tok = Tokenizer.from_file(path)
        self.pad_id = self.tok.token_to_id("<pad>")
        self.bos_id = self.tok.token_to_id("<bos>")
        self.eos_id = self.tok.token_to_id("<eos>")

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)


if __name__ == "__main__":
    t = BPETokenizer()
    text = "Once upon a time, there was a little cat."
    ids = t.encode(text)
    print("Tokens :", [t.tok.id_to_token(i) for i in ids])
    print("IDs    :", ids)
    print("Decoded:", t.decode(ids))
    assert t.decode(ids) == text
    print("OK")