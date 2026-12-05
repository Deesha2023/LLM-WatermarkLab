"""
backend.py
----------
Language-model backends. The watermark code only talks to the small interface
defined by `LMBackend`, so it works unchanged with:

  * HFBackend  - ANY Hugging Face causal LM (GPT-2, Qwen, Llama, Mistral, ...), loaded with
                 `transformers`. Picks device / precision automatically.
  * ToyBackend - an offline word-level n-gram LM trained on a built-in corpus.
                 It exists so the project (and its test-suite) run with no
                 internet, no GPU and no model download. Its absolute numbers
                 are NOT representative of a real LLM.

Pick a model in one line:

    from watermarklab.backend import load_backend
    load_backend("gpt2")                 # any Hugging Face id or local folder
    load_backend(kind="toy")             # the offline toy model

`get_backend()` returns the process-wide backend (loading it on first use, per config.BACKEND).
"""

import math
import re
import warnings
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from . import config
from .hashing import splitmix64, splitmix64_np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(temperature, 1e-6)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def entropy_nats(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    return float(-(p * np.log(p)).sum())


class LMBackend(ABC):
    name = "abstract"
    is_fallback = False
    vocab_size = 0
    eos_id: Optional[int] = None

    @property
    def stop_ids(self) -> set:
        """Token ids that end generation."""
        return {self.eos_id} if self.eos_id is not None else set()

    def encode_prompt(self, prompt: str) -> List[int]:
        """Token ids of a PROMPT (HF backends may add BOS / a chat template). Detection uses encode()."""
        return self.encode(prompt)

    def describe(self) -> Dict:
        """Small summary shown in the dashboard and `check_setup.py`."""
        return {"model": self.name, "vocab_size": self.vocab_size, "device": "cpu",
                "kind": type(self).__name__, "fallback": self.is_fallback}

    @abstractmethod
    def encode(self, text: str) -> List[int]: ...

    @abstractmethod
    def decode(self, ids: List[int]) -> str: ...

    @abstractmethod
    def token_str(self, tid: int) -> str:
        """Surface string of a token; a leading space marks a word start."""

    @abstractmethod
    def next_logits(self, ids: List[int]) -> np.ndarray:
        """Logits over the vocabulary for the token that follows `ids`."""

    def vocab_strings(self) -> List[str]:
        return [self.token_str(i) for i in range(self.vocab_size)]

    def token_keys(self) -> np.ndarray:
        """uint64 hash key for every vocabulary entry."""
        if not hasattr(self, "_token_keys"):
            self._token_keys = splitmix64_np(np.arange(self.vocab_size, dtype=np.uint64))
        return self._token_keys

    def key_of(self, tid: int) -> int:
        return splitmix64(int(tid))

    def entropies(self, ids: List[int], prefix: Optional[List[int]] = None) -> np.ndarray:
        """Next-token entropy at every position of `ids` (default: one call per position)."""
        prefix = list(prefix or [])
        out = []
        for i in range(len(ids)):
            logits = self.next_logits(prefix + list(ids[:i]))
            out.append(entropy_nats(softmax(logits)))
        return np.array(out)

    def perplexity(self, text: str) -> float:
        ids = self.encode(text)
        if len(ids) < 2:
            return float("nan")
        nll = 0.0
        for i in range(1, len(ids)):
            logits = self.next_logits(ids[:i])
            logp = logits - logits.max()
            logp = logp - np.log(np.exp(logp).sum())
            nll -= logp[ids[i]]
        return float(math.exp(nll / (len(ids) - 1)))


# ---------------------------------------------------------------------------
# Toy offline LM
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+|[^\w\s]")


class ToyBackend(LMBackend):
    name = "toy-ngram"

    def __init__(self):
        from .corpus import CORPUS
        words = [w.lower() for w in _TOKEN_RE.findall(CORPUS)]
        counts = Counter(words)
        self._vocab: List[str] = ["<eos>"] + sorted(counts)
        self._index: Dict[str, int] = {w: i for i, w in enumerate(self._vocab)}
        self.vocab_size = len(self._vocab)
        self.eos_id = 0
        self._extra: Dict[int, str] = {}     # out-of-vocabulary words seen by encode()

        ids = [self._index[w] for w in words]
        self._uni = np.full(self.vocab_size, 0.05)
        for i in ids:
            self._uni[i] += 1.0
        self._uni /= self._uni.sum()
        self._bi: Dict[int, Counter] = defaultdict(Counter)
        self._tri: Dict[tuple, Counter] = defaultdict(Counter)
        for a, b in zip(ids, ids[1:]):
            self._bi[a][b] += 1
        for a, b, c in zip(ids, ids[1:], ids[2:]):
            self._tri[(a, b)][c] += 1
        # interpolation weights (a lot of unigram mass keeps entropy usable)
        self._lam = (0.40, 0.35, 0.25)       # trigram, bigram, unigram

    # --- tokenisation ------------------------------------------------------
    def encode(self, text: str) -> List[int]:
        ids = []
        for w in _TOKEN_RE.findall(text):
            w = w.lower()
            if w in self._index:
                ids.append(self._index[w])
            else:
                tid = self.vocab_size + (splitmix64(hash_str(w)) % (1 << 31))
                self._extra[tid] = w
                ids.append(tid)
        return ids

    def token_str(self, tid: int) -> str:
        w = self._vocab[tid] if tid < self.vocab_size else self._extra.get(tid, "<unk>")
        if re.match(r"[A-Za-z0-9]", w):
            return " " + w
        return w

    def decode(self, ids: List[int]) -> str:
        text = "".join(self.token_str(t) for t in ids if t != self.eos_id).strip()
        # capitalise sentence starts for readability
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return text

    # --- model ------------------------------------------------------------
    def next_logits(self, ids: List[int]) -> np.ndarray:
        V = self.vocab_size
        p = self._lam[2] * self._uni            # always keep some unigram mass
        # bigram / trigram evidence only when the preceding tokens are in-vocabulary
        if ids and ids[-1] < V:
            bi = self._bi.get(ids[-1])
            if bi:
                tot = sum(bi.values())
                for k, v in bi.items():
                    p[k] += self._lam[1] * v / tot
            if len(ids) >= 2 and ids[-2] < V:
                tri = self._tri.get((ids[-2], ids[-1]))
                if tri:
                    tot = sum(tri.values())
                    for k, v in tri.items():
                        p[k] += self._lam[0] * v / tot
        p = p / p.sum()
        p[self.eos_id] = 1e-9
        p = p / p.sum()
        return np.log(p)


def hash_str(s: str) -> int:
    from .hashing import string_to_key
    return string_to_key(s)


# ---------------------------------------------------------------------------
# Hugging Face backend
# ---------------------------------------------------------------------------
_MARKERS = ("\u0120", "\u2581")          # "G with dot" (GPT-2/Qwen byte-BPE) and "lower block" (SentencePiece)


def _version_tuple(v: str):
    out = []
    for part in v.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


class HFBackend(LMBackend):
    """
    Wraps any `transformers` causal LM. What it takes care of for you:

      * device + precision      : cuda > mps > cpu; float16 on GPU (config.HF_DEVICE / HF_DTYPE)
      * token strings           : correct for GPT-2, Qwen (byte-level BPE) and Llama (SentencePiece)
                                  tokenizers, so the semantic-anchor watermark can read whole words
      * instruct / chat models  : prompt wrapped in the model's chat template (config.HF_USE_CHAT_TEMPLATE)
      * stop tokens             : every end-of-sequence id the model declares
      * padded vocab rows       : logits of ids the tokenizer does not know are masked out
      * speed                   : key/value cache while generating, one forward pass for entropies
    """

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None,
                 dtype: Optional[str] = None, use_chat_template=None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name or config.BASE_MODEL_NAME
        self.name = self.model_name
        local = bool(config.HF_LOCAL_FILES_ONLY)

        self.device = self._pick_device(device or config.HF_DEVICE)
        torch_dtype = self._pick_dtype(dtype or config.HF_DTYPE)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=local)
        kw = {"low_cpu_mem_usage": True, "local_files_only": local}
        # `torch_dtype` was renamed `dtype` in transformers 4.56
        kw["dtype" if _version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"] = torch_dtype
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kw)
        self.model.eval()
        self.model.to(self.device)

        tok = self.tokenizer
        self.vocab_size = int(self.model.get_output_embeddings().weight.shape[0])
        self._n_tokens = len(tok)                          # ids >= this are padding rows of the output layer
        self.eos_id = tok.eos_token_id
        self.start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        self._stops = self._collect_stop_ids()
        self._special_mask = self._build_special_mask()
        cfg = self.model.config
        self._max_len = int(getattr(cfg, "n_positions", None)
                            or getattr(cfg, "max_position_embeddings", None) or 1024) - 1
        self._chat = self._decide_chat(use_chat_template if use_chat_template is not None
                                       else config.HF_USE_CHAT_TEMPLATE)
        self._tok_strings: Optional[List[str]] = None
        self._past = None
        self._past_ids: List[int] = []

    # ---- setup helpers -----------------------------------------------------
    def _pick_device(self, want: str) -> str:
        torch = self._torch
        if want != "auto":
            return want
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def _pick_dtype(self, want: str):
        torch = self._torch
        if want == "auto":
            return torch.float16 if self.device == "cuda" else torch.float32
        return getattr(torch, want)

    def _collect_stop_ids(self) -> set:
        ids = set()
        if self.tokenizer.eos_token_id is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        gen = getattr(self.model, "generation_config", None)
        eos = getattr(gen, "eos_token_id", None)
        for e in ([eos] if isinstance(eos, int) else (eos or [])):
            ids.add(int(e))
        return ids

    def _build_special_mask(self) -> np.ndarray:
        """True for ids that must never be sampled: padding rows and special tokens (except stop ids)."""
        mask = np.zeros(self.vocab_size, dtype=bool)
        mask[self._n_tokens:] = True
        for i in self.tokenizer.all_special_ids:
            if i is not None and i < self.vocab_size and i not in self._stops:
                mask[i] = True
        return mask

    def _decide_chat(self, setting) -> bool:
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if setting == "auto":
            n = self.model_name.lower()
            return has_template and any(k in n for k in ("instruct", "chat", "-it"))
        return bool(setting) and has_template

    @property
    def stop_ids(self) -> set:
        return self._stops

    def describe(self) -> Dict:
        return {"model": self.model_name, "vocab_size": self.vocab_size, "device": self.device,
                "kind": "HFBackend", "fallback": False, "chat_template": self._chat,
                "parameters_m": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1)}

    # ---- tokenisation ------------------------------------------------------
    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_prompt(self, prompt: str) -> List[int]:
        tok = self.tokenizer
        if self._chat:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
            return tok.encode(text, add_special_tokens=False)
        ids = tok.encode(prompt, add_special_tokens=False)
        if tok.bos_token_id is not None:                   # Llama-style models expect a leading BOS
            ids = [tok.bos_token_id] + ids
        return ids

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

    def token_str(self, tid: int) -> str:
        if self._tok_strings is None:
            n = self._n_tokens
            raw = self.tokenizer.convert_ids_to_tokens(list(range(n)))
            dec = self.tokenizer.batch_decode([[i] for i in range(n)], clean_up_tokenization_spaces=False)
            out = []
            for r, d in zip(raw, dec):
                # a leading space marks "this token starts a new word" (needed by the anchor watermark)
                if r and r[0] in _MARKERS and not d.startswith(" "):
                    d = " " + d
                out.append(d)
            self._tok_strings = out
        return self._tok_strings[tid] if 0 <= tid < len(self._tok_strings) else ""

    # ---- model -------------------------------------------------------------
    def next_logits(self, ids: List[int]) -> np.ndarray:
        torch = self._torch
        ids = (list(ids) or [self.start_id])[-self._max_len:]      # stay inside the context window
        with torch.no_grad():
            # reuse the key/value cache when `ids` extends the previous call by one token
            if self._past is not None and len(ids) == len(self._past_ids) + 1 and ids[:-1] == self._past_ids:
                inp = torch.tensor([[ids[-1]]], device=self.device)
                out = self.model(inp, past_key_values=self._past, use_cache=True)
            else:
                inp = torch.tensor([ids], device=self.device)
                out = self.model(inp, use_cache=True)
            self._past = out.past_key_values
            self._past_ids = ids
        logits = out.logits[0, -1].float().cpu().numpy()[: self.vocab_size].copy()
        logits[self._special_mask] = -1e9
        return logits

    def entropies(self, ids: List[int], prefix: Optional[List[int]] = None) -> np.ndarray:
        """Entropy of the next-token distribution at every position, in ONE forward pass."""
        torch = self._torch
        if not ids:
            return np.array([])
        n = len(ids)
        tail = list(ids)[-self._max_len:]                          # long texts: score the last window
        inp = torch.tensor([[self.start_id] + tail[:-1]], device=self.device)
        with torch.no_grad():
            logits = self.model(inp).logits[0].float()
        logits[:, torch.from_numpy(self._special_mask).to(logits.device)] = -1e9
        probs = torch.softmax(logits, dim=-1)
        ent = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)).cpu().numpy()
        if n > len(tail):                                          # earlier tokens: use the mean entropy
            ent = np.concatenate([np.full(n - len(tail), ent.mean()), ent])
        return ent

    def perplexity(self, text: str) -> float:
        torch = self._torch
        ids = ([self.start_id] + self.encode(text))[: self._max_len]
        if len(ids) < 3:
            return float("nan")
        inp = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            loss = self.model(inp, labels=inp).loss
        return float(torch.exp(loss).item())


# ---------------------------------------------------------------------------
# Choosing / loading a backend
# ---------------------------------------------------------------------------
_BACKEND: Optional[LMBackend] = None


def load_backend(model: Optional[str] = None, kind: Optional[str] = None, **hf_options) -> LMBackend:
    """
    Load a language model and make it the active one. This is the single entry point the
    demo, the dashboard and your own scripts use.

        load_backend("gpt2")                      # Hugging Face id (downloaded once, then cached)
        load_backend("models/tiny-gpt2")          # a local folder
        load_backend(kind="toy")                  # offline toy model
        load_backend("Qwen/Qwen2.5-0.5B-Instruct", device="cpu", dtype="float32")

    kind: "hf", "toy" or "auto" (default: config.BACKEND). With "auto", a failed Hugging Face
    load falls back to the toy model with a warning instead of crashing.
    """
    global _BACKEND
    kind = kind or config.BACKEND
    if model:
        config.BASE_MODEL_NAME = model
    if kind == "toy":
        _BACKEND = ToyBackend()
    elif kind == "hf":
        _BACKEND = HFBackend(config.BASE_MODEL_NAME, **hf_options)
    else:
        try:
            _BACKEND = HFBackend(config.BASE_MODEL_NAME, **hf_options)
        except Exception as exc:     # no torch / no internet / model missing
            warnings.warn(
                f"Could not load Hugging Face model '{config.BASE_MODEL_NAME}' ({exc!r}). "
                "Falling back to the OFFLINE TOY language model; results are for "
                "testing only. Run `python check_setup.py` to see what is missing.",
                RuntimeWarning,
            )
            _BACKEND = ToyBackend()
            _BACKEND.is_fallback = True
    return _BACKEND


def get_backend() -> LMBackend:
    """The active backend; loaded on first use according to config.BACKEND / config.BASE_MODEL_NAME."""
    return _BACKEND if _BACKEND is not None else load_backend()


def set_backend(backend: Optional[LMBackend]) -> None:
    """Force a specific backend object (used by tests)."""
    global _BACKEND
    _BACKEND = backend
