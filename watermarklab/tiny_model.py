"""
tiny_model.py
-------------
Builds a TINY real Hugging Face model (GPT-2 architecture + byte-level BPE tokenizer) on your own
computer in a few seconds, with no internet.

Why it exists: it exercises the *exact* same `transformers` code path as distilgpt2 / Llama / Qwen
(tokenizer, KV-cache, logits, special tokens), so you can check the Hugging Face integration works
on your machine before downloading a big model. The text it writes is only mildly sensible.

    python -m watermarklab.tiny_model            # creates models/tiny-gpt2
    python run_demo.py --model models/tiny-gpt2
"""

import os
import sys
from typing import Optional

from .corpus import CORPUS

DEFAULT_PATH = os.path.join("models", "tiny-gpt2")


def build_tiny_model(path: Optional[str] = None, steps: int = 90, vocab_size: int = 700, seed: int = 0) -> str:
    """Briefly train a ~0.3M parameter GPT-2 on the built-in corpus (kept under-trained on purpose: a model that
    memorises the corpus repeats itself, which makes watermark statistics meaningless) and save it to `path`. Returns the path."""
    import torch
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    path = path or DEFAULT_PATH
    os.makedirs(path, exist_ok=True)
    torch.manual_seed(seed)

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([CORPUS], vocab_size=vocab_size, min_frequency=2, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>", unk_token="<|endoftext|>")
    n_vocab = len(tok)

    cfg = GPT2Config(vocab_size=n_vocab + 6,                   # a few padded rows, like real models have
                     n_positions=256, n_embd=96, n_layer=2, n_head=4,
                     bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    model = GPT2LMHeadModel(cfg)

    ids = tok(CORPUS)["input_ids"]
    data = torch.tensor(ids)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    block, batch = 64, 16
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        starts = torch.randint(0, len(data) - block - 1, (batch,), generator=g)
        x = torch.stack([data[s:s + block] for s in starts])
        loss = model(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return path


if __name__ == "__main__":
    out = build_tiny_model(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Tiny Hugging Face model saved to: {out}")
