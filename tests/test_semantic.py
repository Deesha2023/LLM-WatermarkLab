"""Tests for Feature 2: pluggable anchor analyzers (rules / spaCy / sentence embeddings)."""

import hashlib

import numpy as np
import pytest

from watermarklab import config, lexicon, semantic
from watermarklab.attacks import ATTACKS
from watermarklab.backend import get_backend
from watermarklab.detector import detect_method
from watermarklab.generator import generate_plain, generate_watermarked
from watermarklab.methods import METHODS
from watermarklab.scheme import WatermarkScheme
from watermarklab.semantic import (EmbeddingAnalyzer, RulesAnalyzer, SpacyAnalyzer, available_analyzers,
                                   get_analyzer, leader_clusters)


# ---------------------------------------------------------------- clustering maths
def test_leader_clusters_groups_close_vectors_only():
    words = ["a", "b", "c", "d"]
    vecs = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.05, 1]], dtype=float)
    g = leader_clusters(words, vecs, 0.95)
    assert g["a"] == g["b"] and g["c"] == g["d"] and g["a"] != g["c"]


def test_leader_clusters_is_deterministic_and_order_free():
    rng = np.random.default_rng(0)
    words = [f"w{i:02d}" for i in range(40)]
    vecs = rng.normal(size=(40, 8))
    g1 = leader_clusters(words, vecs, 0.5)
    perm = rng.permutation(40)
    g2 = leader_clusters([words[i] for i in perm], vecs[perm], 0.5)
    assert g1 == g2


def test_zero_vectors_stay_alone():
    g = leader_clusters(["x", "y"], np.zeros((2, 4)), 0.1)
    assert g == {"x": "x", "y": "y"}


# ---------------------------------------------------------------- registry
def test_default_analyzer_is_rules_and_unchanged():
    assert config.ANCHOR_ANALYZER == "rules"
    assert isinstance(get_analyzer(), RulesAnalyzer)
    with pytest.raises(KeyError):
        get_analyzer("nope")


def test_rules_analyzer_matches_lexicon():
    a = RulesAnalyzer()
    assert a.word_label(" huge") == lexicon.canonical_label("huge")
    assert a.is_anchor_word(" computer") and not a.is_anchor_word(" with")


def test_available_analyzers_reports_status():
    info = available_analyzers()
    assert info["rules"][0] is True
    assert set(info) == {"rules", "spacy", "embeddings"}


# ---------------------------------------------------------------- embeddings (stub encoder, no download)
def _stub_encoder(words):
    """Deterministic fake embeddings in which listed synonym groups point the same way."""
    groups = [["large", "huge", "enormous", "gigantic"], ["quick", "rapid", "swift", "speedy"]]
    out = []
    for w in words:
        base = next((g[0] for g in groups if w in g), w)
        seed = int(hashlib.md5(base.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=32)
        if base != w:
            v = v + 0.05 * np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)).normal(size=32)
        out.append(v)
    return np.array(out)


def test_embedding_analyzer_merges_synonyms_that_rules_do_not_know():
    strings = [" large", " gigantic", " huge", " quick", " rapid", " river", " computer", "."]
    a = EmbeddingAnalyzer(encoder=_stub_encoder, threshold=0.9)
    keys, anchors = a.vocab_info(strings)
    assert keys[0] == keys[1] == keys[2]                   # large / gigantic / huge share one key
    assert keys[3] == keys[4] and keys[3] != keys[0]
    assert keys[5] != keys[0] and anchors[5] and not anchors[7]
    assert lexicon.canonical_label("gigantic") != lexicon.canonical_label("large")   # rules miss it


def test_label_depends_only_on_the_word_not_the_context():
    """Generator and detector must agree: a word's key is the same wherever the word appears."""
    a = EmbeddingAnalyzer(encoder=_stub_encoder, threshold=0.9)
    strings = [" large", " huge", " river", "large", "river"]
    k1, _ = a.vocab_info(strings)
    k2, _ = a.vocab_info(list(reversed(strings)))
    assert list(k1) == list(reversed(list(k2)))


def test_embedding_method_roundtrip_and_no_false_positive(prompt):
    semantic.register_analyzer("stub-emb", EmbeddingAnalyzer(encoder=_stub_encoder, threshold=0.9))
    try:
        spec = METHODS["anchor"].with_(analyzer="stub-emb")
        hits = sum(detect_method(generate_watermarked(prompt, spec, 140, seed=3100 + i).text, spec)["is_watermarked"]
                   for i in range(6))
        fps = sum(detect_method(generate_plain(prompt, 140, seed=3200 + i), spec)["is_watermarked"]
                  for i in range(10))
        assert hits >= 5 and fps == 0
    finally:
        semantic.ANALYZERS.pop("stub-emb", None)
        semantic._INSTANCES.pop("stub-emb", None)


def test_analyzer_choice_changes_scheme_keys_but_not_window_methods():
    be = get_backend()
    k_rules = WatermarkScheme(METHODS["anchor"].with_(analyzer="rules"), be).vocab_score_keys()
    semantic.register_analyzer("stub-emb2", EmbeddingAnalyzer(encoder=_stub_encoder, threshold=0.5))
    try:
        k_emb = WatermarkScheme(METHODS["anchor"].with_(analyzer="stub-emb2"), be).vocab_score_keys()
        assert not np.array_equal(k_rules, k_emb)
        b1 = WatermarkScheme(METHODS["basic"].with_(analyzer="rules"), be).vocab_score_keys()
        b2 = WatermarkScheme(METHODS["basic"].with_(analyzer="stub-emb2"), be).vocab_score_keys()
        assert np.array_equal(b1, b2)
    finally:
        semantic.ANALYZERS.pop("stub-emb2", None)
        semantic._INSTANCES.pop("stub-emb2", None)


# ---------------------------------------------------------------- spaCy (skipped when the model is missing)
spacy_ok = available_analyzers()["spacy"][0]
needs_spacy = pytest.mark.skipif(not spacy_ok, reason="spaCy + en_core_web_md not installed")


@needs_spacy
def test_spacy_picks_nouns_and_merges_inflections():
    a = SpacyAnalyzer()
    strings = [" computers", " computer", " running", " quickly", " the", " with", " Paris", "."]
    keys, anchors = a.vocab_info(strings)
    assert keys[0] == keys[1]                                # plural -> lemma
    assert anchors[0] and anchors[1] and anchors[6]          # nouns / proper nouns
    assert not anchors[2] and not anchors[3]                 # verbs / adverbs are not anchors by default
    assert not anchors[4] and not anchors[5] and not anchors[7]


@needs_spacy
def test_spacy_method_roundtrip_and_no_false_positive(prompt):
    spec = METHODS["anchor"].with_(analyzer="spacy")
    hits = sum(detect_method(generate_watermarked(prompt, spec, 140, seed=3300 + i).text, spec)["is_watermarked"]
               for i in range(6))
    fps = sum(detect_method(generate_plain(prompt, 140, seed=3400 + i), spec)["is_watermarked"] for i in range(10))
    assert hits >= 5 and fps == 0


@needs_spacy
def test_spacy_anchor_layer_keeps_evidence_after_paraphrasing(prompt):
    """(The head-to-head spaCy vs rules numbers over all prompts are in README / compare_anchor_analyzers.)"""
    spec = METHODS["anchor"].with_(analyzer="spacy")
    zs = []
    for i in range(10):
        t = generate_watermarked(prompt, spec, 140, seed=3500 + i).text
        zs.append(detect_method(ATTACKS["Paraphrasing"](t), spec)["z_score"])
    assert np.mean(zs) > 3.0


def test_compare_helper_returns_table(prompt):
    from watermarklab.evaluate import compare_anchor_analyzers
    df = compare_anchor_analyzers(["rules"], attacks=["No attack", "Paraphrasing"], prompts=[prompt],
                                  n_samples=2, max_new_tokens=80)
    assert set(df.analyzer) == {"rules"} and len(df) == 2 and "mean_z" in df.columns
