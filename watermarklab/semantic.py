"""
semantic.py
-----------
"Anchor analyzers": the part of the Semantic-Anchor watermark that decides

    (1) which words are ANCHORS   (meaning-bearing words, e.g. "network", "learn")
    (2) which words are SYNONYMS  (words that share one label, e.g. "big" ~ "large" ~ "huge")

Three interchangeable analyzers (pick one by name; the default is "rules"):

    rules       the hand-written synonym table in lexicon.py. Zero dependencies, works offline.
    spacy       spaCy: part-of-speech tags pick the anchors, lemmas merge word forms
                (running/ran -> run) and spaCy's word vectors group synonyms automatically.
    embeddings  sentence-transformers: every word is embedded and near neighbours are grouped.

Why better detection? An attacker who swaps "large" for "huge" breaks a watermark that only
knows its own tiny synonym table. A vector-based analyzer maps both words to the SAME label,
so the anchor layer keeps its evidence. More words are covered, and no hand-written table is needed.

THE ONE RULE EVERY ANALYZER MUST FOLLOW
    A word's label and its anchor status may depend ONLY on the word itself - never on the
    surrounding text. The generator sees partial text and the detector sees the full text; they
    only agree if the label is a pure function of the word. All analyzers here obey this.

HOW TO ADD YOUR OWN: subclass `Analyzer`, implement `word_label()` and `is_anchor_word()`
(and optionally `prepare()` for anything that needs the whole vocabulary), then register it in
`ANALYZERS` at the bottom of this file.
"""

import hashlib
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config, lexicon
from .hashing import string_to_key


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class Analyzer:
    name = "base"
    description = ""

    # ---- what subclasses provide -------------------------------------------
    def word_label(self, word: str) -> str:
        """Label shared by all synonyms / inflections of `word` ('' if `word` is not a word)."""
        raise NotImplementedError

    def is_anchor_word(self, word: str) -> bool:
        """True if `word` is a meaning-bearing word that paraphrasers tend to keep."""
        raise NotImplementedError

    def prepare(self, strings: Sequence[str]) -> None:
        """Optional: look at the whole vocabulary once (used by the vector analyzers to build clusters)."""

    # ---- shared logic (do not override) ------------------------------------
    def shape(self, s: str) -> Tuple[str, bool]:
        """(label, is_anchor) of a vocabulary string, treating mid-word fragments separately."""
        label = self.word_label(s)
        word_start = s.startswith(" ") or not s[:1].isalpha()
        anchor = bool(word_start and self.is_anchor_word(s))
        if not label:
            label = "#" + s.strip()          # punctuation / odd tokens keep their own identity
        elif not word_start:
            label = "##" + label             # mid-word fragments are not merged with whole words
        return label, anchor

    def vocab_info(self, strings: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """(uint64 score key per vocabulary entry, bool anchor mask) - what the scheme consumes."""
        self.prepare(strings)
        keys = np.empty(len(strings), dtype=np.uint64)
        anchors = np.zeros(len(strings), dtype=bool)
        for i, s in enumerate(strings):
            label, anchors[i] = self.shape(s)
            keys[i] = string_to_key(label)
        return keys, anchors


# ---------------------------------------------------------------------------
# 1) rules (the original behaviour)
# ---------------------------------------------------------------------------
class RulesAnalyzer(Analyzer):
    name = "rules"
    description = "Hand-written synonym clusters + stopword list (offline, no dependencies)"

    def word_label(self, word: str) -> str:
        return lexicon.canonical_label(word)

    def is_anchor_word(self, word: str) -> bool:
        return lexicon.is_anchor(word, config.ANCHOR_MIN_LEN)


# ---------------------------------------------------------------------------
# Shared machinery for the vector-based analyzers
# ---------------------------------------------------------------------------
def leader_clusters(words: List[str], vectors: np.ndarray, threshold: float) -> Dict[str, str]:
    """
    Group words whose vectors have cosine similarity >= threshold with a "leader" word.

    Deterministic: words are visited in alphabetical order, the first unassigned word becomes a
    leader and absorbs every unassigned word that is close enough. Every member is within
    `threshold` of its leader, so clusters cannot chain into giant blobs.
    Returns {word: leader}. Words with a zero vector stay alone.
    """
    order = sorted(range(len(words)), key=lambda i: words[i])
    vec = vectors.astype(np.float32)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    unit = np.divide(vec, norms, out=np.zeros_like(vec), where=norms > 0)
    has_vec = (norms[:, 0] > 0)
    assigned = np.zeros(len(words), dtype=bool)
    out: Dict[str, str] = {}
    remaining = np.array(order, dtype=np.int64)
    pos = 0
    while pos < len(order):
        i = order[pos]
        pos += 1
        if assigned[i]:
            continue
        assigned[i] = True
        out[words[i]] = words[i]
        if not has_vec[i]:
            continue
        cand = remaining[~assigned[remaining]]
        cand = cand[has_vec[cand]]
        if len(cand) == 0:
            continue
        sims = unit[cand] @ unit[i]
        for j in cand[sims >= threshold]:
            assigned[j] = True
            out[words[j]] = words[i]
        remaining = remaining[~assigned[remaining]]
    return out


class VectorAnalyzer(Analyzer):
    """
    Base of the spaCy / embedding analyzers. Subclasses supply, for a list of candidate words,
    a normalised form (lemma) and a vector; this class does the clustering.
    """

    def __init__(self, threshold: Optional[float] = None, min_len: Optional[int] = None,
                 use_rules_table: bool = True):
        self.threshold = config.ANCHOR_SIM_THRESHOLD if threshold is None else threshold
        self.min_len = config.ANCHOR_MIN_LEN if min_len is None else min_len
        self.use_rules_table = use_rules_table      # also merge the hand-written clusters (high precision)
        self._label: Dict[str, str] = {}          # normalised word -> cluster label
        self._anchor: Dict[str, bool] = {}        # normalised word -> is anchor
        self._prepared_for: Optional[int] = None
        self._rules = RulesAnalyzer()

    # ---- to implement ------------------------------------------------------
    def analyse_words(self, words: List[str]) -> Tuple[List[str], np.ndarray, List[bool]]:
        """For each word return (lemma, vector, is_anchor)."""
        raise NotImplementedError

    # ---- shared ------------------------------------------------------------
    @staticmethod
    def _candidates(strings: Sequence[str]) -> List[str]:
        seen = set()
        for s in strings:
            if s.startswith(" "):                 # only whole-word starts can be anchors
                w = lexicon.normalise(s)
                if w:
                    seen.add(w)
        return sorted(seen)

    def prepare(self, strings: Sequence[str]) -> None:
        sig = hash(tuple(strings[:2000])) ^ len(strings)
        if self._prepared_for == sig:
            return
        words = [w for w in self._candidates(strings) if len(w) >= self.min_len and w not in lexicon.STOPWORDS]
        lemmas, vecs, anchors = self.analyse_words(words)
        self._anchor = {w: bool(a) for w, a in zip(words, anchors)}
        # cluster the distinct lemmas of the anchor words (one vector per lemma)
        lemma_vec: Dict[str, np.ndarray] = {}
        for w, lem, v, a in zip(words, lemmas, vecs, anchors):
            if a and lem not in lemma_vec:
                lemma_vec[lem] = v
        names = list(lemma_vec)
        if names:
            groups = leader_clusters(names, np.stack([lemma_vec[n] for n in names]), self.threshold)
        else:
            groups = {}
        if self.use_rules_table:
            groups = self._merge_rules_table(groups, names)
        self._label = {}
        for w, lem, a in zip(words, lemmas, anchors):
            self._label[w] = groups.get(lem, lem) if a else lem
        self._prepared_for = sig

    @staticmethod
    def _merge_rules_table(groups: Dict[str, str], lemmas: List[str]) -> Dict[str, str]:
        """Union the vector clusters with the curated synonym table: vectors ADD coverage, never remove it."""
        parent: Dict[str, str] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for lem in lemmas:
            leader = groups.get(lem, lem)
            ra, rb = find(lem), find(leader)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        by_rules: Dict[str, str] = {}
        for lem in lemmas:
            head = lexicon.canonical_label(lem)
            if head in by_rules:
                ra, rb = find(lem), find(by_rules[head])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                by_rules[head] = lem
        return {lem: find(lem) for lem in lemmas}

    def word_label(self, word: str) -> str:
        w = lexicon.normalise(word)
        if not w:
            return ""
        return self._label.get(w) or self._rules.word_label(word)

    def is_anchor_word(self, word: str) -> bool:
        return self._anchor.get(lexicon.normalise(word), False)

    def n_clusters(self) -> int:
        return len({v for w, v in self._label.items() if self._anchor.get(w)})

    def n_anchor_words(self) -> int:
        return sum(self._anchor.values())


# ---------------------------------------------------------------------------
# 2) spaCy
# ---------------------------------------------------------------------------
class SpacyAnalyzer(VectorAnalyzer):
    name = "spacy"
    description = "spaCy part-of-speech tags + lemmas + word vectors (pip install spacy; python -m spacy download en_core_web_md)"

    def __init__(self, model: Optional[str] = None, **kw):
        super().__init__(**kw)
        self.model = model or config.SPACY_MODEL
        self._nlp = None

    def _load(self):
        if self._nlp is None:
            try:
                import spacy
            except ImportError as exc:
                raise ImportError("The 'spacy' analyzer needs spaCy:  pip install spacy") from exc
            try:
                self._nlp = spacy.load(self.model, disable=["parser", "ner"])
            except OverflowError as exc:
                raise OSError('spaCy cannot load its model (known preshed bug). Fix:  pip install "preshed==3.0.12"') from exc
            except OSError as exc:
                raise OSError(f"spaCy model '{self.model}' is not installed. Run:  "
                              f"python -m spacy download {self.model}") from exc
            if not self._nlp.vocab.vectors.shape[0]:
                raise OSError(f"spaCy model '{self.model}' has no word vectors. Use a '_md' or '_lg' model "
                              f"(python -m spacy download en_core_web_md).")
        return self._nlp

    def analyse_words(self, words):
        nlp = self._load()
        lemmas, vecs, anchors = [], [], []
        dim = nlp.vocab.vectors.shape[1]
        for doc, w in zip(nlp.pipe(words, batch_size=2000), words):
            tok = doc[0] if len(doc) else None
            if tok is None:
                lemmas.append(w); vecs.append(np.zeros(dim, dtype=np.float32)); anchors.append(False)
                continue
            lemma = lexicon.normalise(tok.lemma_) or w
            lex = nlp.vocab[lemma]
            vec = lex.vector if lex.has_vector else (tok.vector if tok.has_vector else np.zeros(dim, dtype=np.float32))
            # content POS AND the word is a real, known word (filters mid-word fragments such as "compu")
            anchors.append(tok.pos_ in config.SPACY_ANCHOR_POS and bool(tok.has_vector or lex.has_vector))
            lemmas.append(lemma)
            vecs.append(np.asarray(vec, dtype=np.float32))
        return lemmas, np.stack(vecs) if vecs else np.zeros((0, dim)), anchors


# ---------------------------------------------------------------------------
# 3) sentence embeddings
# ---------------------------------------------------------------------------
class EmbeddingAnalyzer(VectorAnalyzer):
    name = "embeddings"
    description = "sentence-transformers word embeddings (pip install sentence-transformers)"

    def __init__(self, model: Optional[str] = None, encoder: Optional[Callable[[List[str]], np.ndarray]] = None,
                 **kw):
        """`encoder` lets you plug in any function  list[str] -> (n, d) array  (used by the tests)."""
        super().__init__(**kw)
        self.model = model or config.EMBEDDING_MODEL
        self._encoder = encoder
        self._st = None

    def _encode(self, words: List[str]) -> np.ndarray:
        if self._encoder is not None:
            return np.asarray(self._encoder(words), dtype=np.float32)
        if self._st is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("The 'embeddings' analyzer needs sentence-transformers:  "
                                  "pip install sentence-transformers") from exc
            self._st = SentenceTransformer(self.model, device="cpu")
        return np.asarray(self._st.encode(words, batch_size=256, show_progress_bar=False,
                                          normalize_embeddings=True), dtype=np.float32)

    def _cached_encode(self, words: List[str]) -> np.ndarray:
        """Embeddings are slow for a 50k vocabulary, so they are cached on disk (results/cache)."""
        if self._encoder is not None:
            return self._encode(words)
        tag = hashlib.md5((self.model + "|" + "\n".join(words)).encode()).hexdigest()[:16]
        path = os.path.join(config.RESULTS_DIR, "cache", f"emb_{tag}.npy")
        try:
            return np.load(path)
        except Exception:
            pass
        vecs = self._encode(words)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, vecs)
        except Exception:
            pass
        return vecs

    def analyse_words(self, words):
        # light stemming merges inflections; real meaning-grouping is done by the embeddings
        lemmas = [lexicon.stem(w) for w in words]
        uniq = sorted(set(lemmas))
        vec_of = dict(zip(uniq, self._cached_encode(uniq))) if uniq else {}
        vecs = [vec_of[l] for l in lemmas]
        anchors = [True] * len(words)          # stopwords / short words were already removed
        return lemmas, np.stack(vecs) if vecs else np.zeros((0, 1)), anchors


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
ANALYZERS: Dict[str, Callable[[], Analyzer]] = {
    "rules": RulesAnalyzer,
    "spacy": SpacyAnalyzer,
    "embeddings": EmbeddingAnalyzer,
}

_INSTANCES: Dict[str, Analyzer] = {}


def get_analyzer(name: Optional[str] = None) -> Analyzer:
    """Shared analyzer instance by name (None -> config.ANCHOR_ANALYZER)."""
    name = name or config.ANCHOR_ANALYZER
    if name not in ANALYZERS:
        raise KeyError(f"Unknown analyzer {name!r}. Options: {list(ANALYZERS)}")
    if name not in _INSTANCES:
        _INSTANCES[name] = ANALYZERS[name]()
    return _INSTANCES[name]


def register_analyzer(name: str, analyzer: Analyzer) -> None:
    """Install a custom analyzer instance (also used by the tests)."""
    ANALYZERS[name] = lambda a=analyzer: a
    _INSTANCES[name] = analyzer


def available_analyzers() -> Dict[str, Tuple[bool, str]]:
    """{name: (usable?, note)} - powers `check_setup.py` and the dashboard selector."""
    out = {"rules": (True, RulesAnalyzer.description)}
    try:
        import spacy
        try:
            spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])
            out["spacy"] = (True, f"spaCy {spacy.__version__} + {config.SPACY_MODEL}")
        except OSError:
            out["spacy"] = (False, f"model missing: python -m spacy download {config.SPACY_MODEL}")
        except OverflowError:
            out["spacy"] = (False, 'spaCy model fails to load (known preshed bug): pip install "preshed==3.0.12"')
        except Exception as exc:                      # never let a broken optional package crash the project
            out["spacy"] = (False, f"spaCy could not load the model ({type(exc).__name__}: {exc})")
    except ImportError:
        out["spacy"] = (False, "not installed: pip install spacy")
    try:
        import sentence_transformers
        out["embeddings"] = (True, f"sentence-transformers {sentence_transformers.__version__} ({config.EMBEDDING_MODEL})")
    except ImportError:
        out["embeddings"] = (False, "not installed: pip install sentence-transformers")
    return out
