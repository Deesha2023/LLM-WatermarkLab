"""
Tests for Feature 1: Hugging Face Transformers integration.

No download needed: a tiny GPT-2 (+ byte-level BPE tokenizer) is built locally, so the REAL `transformers`
code path (tokenizer, KV cache, logits, special tokens, device handling) is exercised. The tests are
skipped automatically when torch / transformers are not installed.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from watermarklab import config
from watermarklab.backend import (HFBackend, LMBackend, ToyBackend, entropy_nats, get_backend, load_backend,
                                  set_backend, softmax)
from watermarklab.detector import detect_method
from watermarklab.generator import generate_plain, generate_watermarked
from watermarklab.methods import METHODS
from watermarklab.tiny_model import build_tiny_model

PROMPT = "Explain what artificial intelligence is to a beginner."


@pytest.fixture(scope="module")
def tiny_path(tmp_path_factory):
    return build_tiny_model(str(tmp_path_factory.mktemp("models") / "tiny-gpt2"))


@pytest.fixture
def hf(tiny_path):
    """Activate the tiny HF model for one test, then put the offline toy model back."""
    previous = get_backend()
    backend = load_backend(tiny_path, kind="hf")
    yield backend
    set_backend(previous)


def test_loads_local_model_and_describes_itself(hf):
    info = hf.describe()
    assert isinstance(hf, HFBackend) and isinstance(hf, LMBackend)
    assert info["device"] in ("cpu", "cuda", "mps") and info["kind"] == "HFBackend"
    assert info["parameters_m"] > 0 and hf.vocab_size >= hf._n_tokens > 100


def test_encode_decode_roundtrip(hf):
    text = "Machine learning improves with experience."
    assert hf.decode(hf.encode(text)) == text


def test_token_strings_mark_word_starts(hf):
    ids = hf.encode(" learning")
    assert hf.token_str(ids[0]).startswith(" ")             # byte-BPE 'G-dot' marker became a real space
    assert hf.token_str(hf.vocab_size + 5) == ""            # out-of-range ids are harmless


def test_prompt_gets_bos_but_detection_text_does_not(hf):
    assert hf.encode_prompt("hello world") == [hf.start_id] + hf.encode("hello world")


def test_kv_cache_gives_same_logits_as_full_pass(hf):
    ids = hf.encode_prompt(PROMPT)
    hf.next_logits(ids)
    cached = hf.next_logits(ids + [ids[1]])                  # extends by one token -> uses the cache
    hf._past = None
    full = hf.next_logits(ids + [ids[1]])
    assert np.abs(cached - full).max() < 1e-3


def test_one_pass_entropy_matches_step_by_step(hf):
    ids = hf.encode(PROMPT)
    fast = hf.entropies(ids)
    slow = [entropy_nats(softmax(hf.next_logits([hf.start_id] + ids[:i]))) for i in range(len(ids))]
    assert np.abs(fast - np.array(slow)).max() < 1e-3


def test_padding_rows_and_special_tokens_are_never_sampled(hf):
    logits = hf.next_logits(hf.encode_prompt(PROMPT))
    assert len(logits) == hf.vocab_size
    assert (logits[hf._n_tokens:] < -1e8).all()              # padded output rows are masked
    assert hf.eos_id in hf.stop_ids and logits[hf.eos_id] > -1e8   # but the stop token stays reachable


def test_long_input_is_truncated_not_crashed(hf):
    long_ids = hf.encode(PROMPT * 120)
    assert len(long_ids) > hf._max_len
    assert np.isfinite(hf.next_logits(long_ids)).all() and np.isfinite(hf.entropies(long_ids)).all()


def test_perplexity_is_finite(hf):
    assert 1 < hf.perplexity("Machine learning improves with experience.") < 1e6


def test_generation_is_reproducible_on_hf(hf):
    a = generate_watermarked(PROMPT, "basic", 50, seed=3).text
    assert a == generate_watermarked(PROMPT, "basic", 50, seed=3).text
    assert a != generate_watermarked(PROMPT, "basic", 50, seed=4).text


@pytest.mark.parametrize("key", list(METHODS))
def test_every_method_works_on_a_hugging_face_model(hf, key):
    spec = METHODS[key]
    detected = fps = payload_ok = 0
    n = 6
    for i in range(n):
        payload = (37 * i + 11) % 256 if spec.ecc else None
        g = generate_watermarked(PROMPT, key, 120, payload=payload, seed=10 + i)
        d = detect_method(g.text, key)
        detected += d["is_watermarked"]
        payload_ok += (d.get("payload") == g.payload) if spec.ecc else 0
        fps += detect_method(generate_plain(PROMPT, 120, seed=100 + i), key)["is_watermarked"]
    assert detected >= n - 1, f"{key}: detected {detected}/{n}"
    assert fps == 0
    if spec.ecc:
        assert payload_ok >= n - 2


def test_auto_mode_falls_back_to_toy_when_model_is_missing():
    old_name, old_local, previous = config.BASE_MODEL_NAME, config.HF_LOCAL_FILES_ONLY, get_backend()
    config.HF_LOCAL_FILES_ONLY = True
    try:
        with pytest.warns(RuntimeWarning, match="OFFLINE TOY"):
            b = load_backend("definitely/not-a-real-model", kind="auto")
        assert isinstance(b, ToyBackend) and b.is_fallback
        with pytest.raises(Exception):
            load_backend("definitely/not-a-real-model", kind="hf")        # explicit hf mode must not hide errors
    finally:
        config.BASE_MODEL_NAME, config.HF_LOCAL_FILES_ONLY = old_name, old_local
        set_backend(previous)


def test_chat_template_wraps_prompt_for_instruct_models(hf):
    hf.tokenizer.chat_template = "{% for m in messages %}<<{{ m['content'] }}>>{% endfor %}{% if add_generation_prompt %}[A]{% endif %}"
    hf._chat = True
    text = hf.decode(hf.encode_prompt("hi there"))
    assert "<<hi there>>" in text and text.endswith("[A]")
