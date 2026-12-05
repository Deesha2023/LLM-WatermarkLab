# LLM-WatermarkLab

**A Robustness-Aware Framework for Watermarking and Detection of AI-Generated Text**

A working implementation of the B.Tech major-project synopsis: it generates AI text with a hidden
watermark, detects the watermark, attacks the text (paraphrasing, translation, synonym swaps,
AI rewriting, deletion, restructuring) and measures how well the watermark survives.

**Version 2** added three watermark features (Semantic-Anchor recovery, Adaptive Strength, Error-Correcting
payload). **Version 3** (this version) adds two upgrades on top:

| # | Upgrade | What you get |
|---|---|---|
| A | **Hugging Face Transformers integration** | Use *any* causal language model from the Hugging Face Hub (GPT-2, Qwen, Llama, Mistral, TinyLlama, ...) or a local folder: `python run_demo.py --model gpt2`. Device (GPU/CPU), precision, chat templates and stop tokens are handled for you. |
| B | **Smarter semantic-anchor detection** | Pick how anchor words and synonyms are found: `rules` (built-in table, default), `spacy` (part-of-speech + lemmas + word vectors) or `embeddings` (sentence-transformers). Measured: spaCy keeps the watermark detectable more often after paraphrasing (see section 6). |

Everything still runs on a normal laptop CPU with no API keys. Real models are optional.

## Quick start

**Easiest:** Windows - double-click `install.bat`. Mac/Linux - run `./install.sh`.
It creates a virtual environment, installs everything (including spaCy and its English model) and runs a self-check.

**Or by hand:**
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt   # installs everything, ~3-6 GB because of PyTorch
python check_setup.py             # "is my computer ready?"
streamlit run app.py              # open the dashboard   (or: python run_demo.py --quick)
```

Want the upgrades? Both are one flag:
```bash
python run_demo.py --quick --model gpt2 --analyzer spacy
```

---

## 1. What's in this folder

```
LLM-WatermarkLab/
├── app.py                      <- the dashboard (4 tabs)
├── run_demo.py                 <- command-line end-to-end demo (python run_demo.py [--quick] [--model X] [--analyzer Y])
├── check_setup.py              <- "is my computer ready?" checker
├── requirements.txt
├── watermarklab/
│   ├── config.py               <- ALL settings (model, strengths, thresholds, feature parameters)
│   ├── methods.py              <- registry of the 6 watermark methods (MethodSpec)
│   ├── scheme.py               <- shared math: context keys, green lists, anchors, adaptive strength, payload slots
│   ├── generator.py            <- plants the watermark while text is generated
│   ├── detector.py             <- statistical detector (all methods) + ML classifier + hybrid
│   ├── ecc.py                  <- Hamming(7,4) + CRC + soft ML decoder   (feature 3)
│   ├── lexicon.py              <- built-in anchor words + synonym table   (the `rules` analyzer)
│   ├── semantic.py             <- anchor analyzers: rules / spacy / embeddings   (upgrade B)
│   ├── attacks.py              <- 7 attacks (synonym, paraphrase, back-translation, LLM rewrite, ...)
│   ├── evaluate.py             <- benchmark, robustness table, fluency/robustness trade-off
│   ├── backend.py              <- Hugging Face backend (any causal LM) + offline toy-LM backend   (upgrade A)
│   ├── tiny_model.py           <- builds a tiny local Hugging Face model to test without internet
│   ├── corpus.py               <- tiny corpus for the offline toy LM
│   ├── hashing.py              <- deterministic 64-bit hashing
│   └── utils.py                <- text-quality and perplexity helpers
├── data/prompts.txt            <- 12 sample prompts
├── tests/                      <- 89 automated tests (no model download needed)
└── results/                    <- benchmark output is saved here
```

---

## 2. Installation (step by step)

1. **Python 3.9+** (`python3 --version`).
2. Unzip and enter the folder: `unzip LLM-WatermarkLab.zip && cd LLM-WatermarkLab`
3. (Recommended) virtual environment: `python3 -m venv venv`, then
   `source venv/bin/activate` (Mac/Linux) or `venv\Scripts\activate` (Windows).
4. `pip install -r requirements.txt` (2-5 minutes; PyTorch is the big one).
5. spaCy and its English model are included in `requirements.txt`; nothing extra to do. (`preshed` is pinned to 3.0.12 on purpose: newer versions break spaCy model loading.)
6. `python check_setup.py` - prints what works and the exact command to fix anything that does not.

The AI model itself (`distilgpt2`, ~330 MB) downloads automatically the first time you generate text.

> **No internet / no PyTorch?** The project still runs. It automatically falls back to a small
> **offline toy language model** and prints a clear warning. Everything (generation, detection,
> attacks, benchmark, dashboard, tests) works, but the *numbers are for testing only* - they are not
> representative of a real LLM. Force it with `WATERMARKLAB_BACKEND=toy`, or force the real model with
> `WATERMARKLAB_BACKEND=hf`.

### Using a different Hugging Face model (upgrade A)

Pick the model in whichever way is easiest - all three do the same thing:

| How | Example |
|---|---|
| Command line | `python run_demo.py --model gpt2` |
| Dashboard | open **Model & detection settings**, choose a model (or *Custom*), click **Load this model** |
| Your own code | `from watermarklab.backend import load_backend`<br>`load_backend("Qwen/Qwen2.5-0.5B-Instruct")` |
| Permanent default | edit `BASE_MODEL_NAME` in `config.py`, or `export WATERMARKLAB_MODEL=gpt2` |

Any **causal LM** works: a Hub id (`gpt2`, `Qwen/Qwen2.5-0.5B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, ...)
or a local folder. Models are downloaded once and cached by Hugging Face. What `HFBackend` does for you:

- **Device and precision** - uses CUDA, then Apple MPS, then CPU; float16 on a GPU (`HF_DEVICE`, `HF_DTYPE` in `config.py`).
- **Different tokenizers** - GPT-2/Qwen (byte-BPE) and Llama (SentencePiece) both give the anchor watermark proper whole-word tokens.
- **Chat / instruct models** - the prompt is wrapped in the model's chat template automatically for `*-Instruct` / `*-Chat` models (`HF_USE_CHAT_TEMPLATE`).
- **Stop tokens and padded vocab** - every end-of-sequence id is honoured; unused output rows are never sampled.
- **Speed** - key/value cache while generating, one forward pass for entropies.
- **Safe fallback** - in `auto` mode a failed load falls back to the toy model with a warning; `hf` mode raises the real error.

> Larger models give more realistic text but are slower on CPU. Start with `distilgpt2` or `gpt2`;
> `Qwen/Qwen2.5-0.5B-Instruct` is a good step up. Watermark strength was tuned on small models - if a bigger
> model's detection rate looks low, raise `WATERMARK_STRENGTH` a little (more bias = more robust, less fluent).

**No internet? Prove the Hugging Face code works anyway:** `python check_setup.py --offline` builds a tiny local
GPT-2 in ~20 seconds and runs it through the real `transformers` code path. Then
`python run_demo.py --model models/tiny-gpt2 --quick` (its text is gibberish by design; the pipeline is what is tested).

---

## 3. Testing the installation

**Option A - fast offline test (~10 seconds, no download):**
```bash
pytest tests/ -v
```
Expected: `89 passed` (the Hugging Face tests build a tiny local model, so no download; they skip themselves if PyTorch is missing, and the spaCy tests skip if the model is missing). This checks the hashing, green-list statistics, false-positive rate, every
attack, the ECC code, adaptive strength, anchor recovery and the benchmark plumbing.

**Option B - full end-to-end demo:**
```bash
python run_demo.py --quick      # a few minutes on CPU with the real model
python run_demo.py              # full benchmark (12 prompts x 2 samples x 6 methods x 7 attacks)
python run_demo.py --real-attacks   # use real NLP-model attacks (~600 MB extra downloads)
python run_demo.py --model gpt2 --analyzer spacy --quick   # real model + smarter anchors
```
It walks through generation, detection, attack, the ML classifier, each new feature, and the full
benchmark, then saves tables to `results/`. `--quick` uses very few samples, so its percentages are
noisy - use the full run for numbers you report.

---

## 4. The dashboard

```bash
streamlit run app.py
```

Under the title, **Model & detection settings** lets you switch the language model and the anchor analyzer without touching code.

| Tab | What it does |
|---|---|
| **Generate & Detect** | Pick any of the 6 methods (or plain text), generate, see detected? / confidence / z-score / p-value. For error-correcting methods you also type the hidden payload and see the decoded one. |
| **Attack Lab** | Attack any text with any of 7 attacks, choose which detector to use, compare before vs after (and whether the payload survived). |
| **Benchmark Results** | Run the whole benchmark: headline detection table, **robustness-vs-fluency trade-off** chart, text-quality chart, payload-recovery chart, CSV download. |
| **Special Features Lab** | One interactive demo per new feature: anchor words highlighted with per-layer z-scores before/after attack; bias-vs-uncertainty chart; per-slot payload vote chart. |

---

## 5. How the three new features work

All methods share one idea: for each position the scheme derives a secret **context key** from the
text so far, splits candidate words into a *target set* and the rest, and the generator adds a small
logit bonus δ to target words. The detector recomputes the same keys from the text alone and counts how
many words landed in their target set (a z-test).

### 5.1 Semantic-Anchor Watermark Recovery  (`scheme.py`, `lexicon.py`, `detector.py`)
Standard watermarks seed on the previous 1-4 *tokens*, so changing one word breaks the next several
checks. This method has two layers:

1. **Context layer** - seeded on the latest **anchor** (a meaning-bearing content word: >= 4 letters, not a
   stopword). Replacing a function word does not disturb it. Words are judged by their **synonym-cluster
   label** (`big/large/huge` and `run/runs/running` share one label), so swaps *inside* a cluster change nothing
   (this is unit-tested to give an identical z-score).
2. **Anchor layer** - a context-free watermark on the anchor words themselves (green clusters get a bonus δ_a).
   It does not depend on neighbours, so it keeps working when edits scramble the context.

**Recovery:** the detector computes `z_context`, `z_anchor` and the Stouffer combination
`(z_context + z_anchor)/sqrt(2)` and reports the best. All three are ~N(0,1) without a watermark, and the
z >= 4 threshold is strict enough that taking the best of three costs almost no false-positive budget
(measured FPR is 0). Repeated (context, word) pairs and repeated anchors are counted once.

### 5.2 Adaptive Watermark Strength  (`scheme.py`, `generator.py`, `detector.py`)
At each step the generator measures the model's **entropy** H:

```
delta_t = DELTA_MIN + (DELTA_MAX - DELTA_MIN) * clip((H - H_low) / (H_high - H_low), 0, 1)
```
plus a small feedback boost if the running share of target words falls behind. Predictable steps
(one obvious word) get almost no bias, so fluency is protected; open-ended steps get a strong bias, so
the signal is concentrated where it is cheap. The detector uses per-token weights from the same
entropy, via a weighted z-test that stays valid under the "no watermark" null.

### 5.3 Error-Correcting Watermark  (`ecc.py`, `scheme.py`, `detector.py`)
```
payload (8 bits) -> + CRC-4 -> Hamming(7,4) per nibble -> 21-bit codeword
each token -> slot = hash(context) mod 21 -> votes for that codeword bit (green list = "bit 0" or "bit 1" half of the vocabulary)
```
Because the slot comes from a *hash of the context*, not from the token position, insertions and
deletions do not shift every later vote out of sync. Decoding is **soft maximum-likelihood over all 256
valid payloads**, which also handles empty slots and is the optimal use of the votes. Detection evidence is
the agreement between the votes and the decoded codeword, **Bonferroni-corrected for the 2^8 payloads the
decoder could have picked** (otherwise a random text would always "decode" to something). The result also
reports the classic hard-decision Hamming + CRC check as a second opinion, and how many bit errors were
corrected. Payloads need roughly 100+ tokens (`ECC_MIN_TOKENS`) to decode reliably.

### 5.4 Smarter anchor detection  (`semantic.py`)  - upgrade B
The anchor watermark needs two answers about every word: **is it an anchor?** and **which synonym group is it in?**
`semantic.py` offers three interchangeable "analyzers":

| Analyzer | How it decides | Needs |
|---|---|---|
| `rules` (default) | long non-stopword = anchor; hand-written synonym table | nothing (offline) |
| `spacy` | **part of speech** picks anchors (nouns / proper nouns survive paraphrasing best); **lemmas** merge `ran/runs/running`; **word vectors** group close words; the built-in table is merged in too | `pip install spacy` + `python -m spacy download en_core_web_md` |
| `embeddings` | every word is embedded with a sentence-transformers model and close words are grouped (cached on disk) | `pip install sentence-transformers` |

Choose one: `python run_demo.py --analyzer spacy`, the dashboard settings panel, `ANCHOR_ANALYZER` in `config.py`,
or per method: `METHODS["anchor"].with_(analyzer="spacy")`.

**The rule that keeps it correct:** a word's label may depend *only on the word itself*, never on the sentence around it.
The generator sees half-written text and the detector sees the finished text; they only agree if the label is a pure function
of the word. All three analyzers obey this (tested).

**Add your own analyzer:** subclass `Analyzer` in `semantic.py`, implement `word_label()` and `is_anchor_word()`, then call `register_analyzer("mine", MyAnalyzer())`.

**Measure it yourself:**
```python
from watermarklab.evaluate import compare_anchor_analyzers
print(compare_anchor_analyzers(["rules", "spacy"]))     # same prompts, seeds and attacks; only the analyzer changes
```

---

## 6. Understanding the results

- **Detection accuracy** - % of texts still flagged as AI-generated. Higher = survives better.
- **Control column / false-positive rate** - % of *plain* (un-watermarked) texts wrongly flagged. Must stay ~0.
- **z-score / p-value** - statistical evidence. z >= 4.0 (`Z_SCORE_THRESHOLD`) means "watermarked".
- **Confidence** - a logistic of `(z - threshold)`: exactly **50% at the decision boundary**, ~73% one z-unit
  above it. (The raw one-sided p-value saturates at 100% for any z > 4, which hides before/after-attack
  differences, so it is reported separately as `p_value`.)
- **Text quality** - word/bigram overlap between attacked and original text (embeddings if installed).
- **Perplexity vs plain** - the fluency cost of watermarking: perplexity of watermarked text divided by
  that of plain text from the same model (lower = less damage).
- **Payload recovery** - % of runs where the decoded payload exactly equals the embedded one.

**Read robustness together with fluency cost.** A bigger bias δ makes *any* method more robust but
hurts text; the Benchmark tab therefore plots detection-under-attack against perplexity. Adaptive Strength
is compared with Basic **at matched fluency** (Basic at δ = 2.2), not at matched δ.

### Example results (offline toy model, 24 samples per cell - NOT representative of a real LLM)

| Method | No attack | Mean under 7 attacks | False positives | Perplexity vs plain |
|---|---|---|---|---|
| Basic Statistical | 87.5% | 44.6% | 0% | 1.60x |
| Context-Aware (Proposed) | 100% | 26.2% | 0% | 1.53x |
| **Semantic-Anchor** | 95.8% | 53.0% | 0% | 1.63x |
| **Adaptive Strength** | 100% | **80.4%** | 0% | 1.66x |
| **Error-Correcting** | 91.7% | 45.8% | 0% | 2.03x |
| **Full (Anchor+Adaptive+ECC)** | 100% | 58.3% | 0% | 1.71x |

Hidden-payload recovery: Error-Correcting 95.8% with no attack and 58-100% under attacks (hardest:
LLM rewriting); Full 95.8% with no attack and 46-92% under attacks.

What to take from this (on this toy model): Adaptive Strength gives a large robustness gain at about the same
fluency cost as Basic; Semantic-Anchor gives a modest gain at about the same cost; the error-correcting payload
costs more fluency (its per-token bias is stronger and it needs the multiple-testing correction) but adds a
capability the others lack - a message that can be read back. The window-4 "Context-Aware" method is *less*
robust than Basic under edits in this benchmark (a longer seed window breaks on more edits). **Re-run the
benchmark with the real model before drawing conclusions for your report** - effects can differ on a real LLM.

### Upgrade B measured: rules vs spaCy analyzer (offline toy model, Semantic-Anchor method)

12 prompts x 6 samples = 72 texts per cell, identical seeds and attacks; only the analyzer differs.
Detection rate (and mean z-score):

| Attack | `rules` | `spacy` |
|---|---|---|
| No attack | 97% (5.58) | 100% (5.86) |
| Synonym Replacement | 64% (4.26) | **78%** (4.59) |
| Paraphrasing | 64% (4.32) | **85%** (4.70) |
| LLM Rewriting | 28% (3.40) | 31% (3.56) |

Honest reading: spaCy helps clearly for synonym swaps and paraphrasing, and barely for heavy rewriting. Two findings
shaped the defaults: (1) restricting anchors to **nouns/proper nouns** beat using verbs/adjectives/adverbs too (those
get swapped most); (2) merging words by vector similarity at a **loose** threshold made detection *worse* (it
collapses many unrelated words into one group), so the threshold is a strict `0.9`. Plain word vectors alone were not
better than the hand-written table; the gain comes from part-of-speech selection + lemmas + vectors + the table together.
These numbers come from the toy model and the offline simulated attacks - re-run `compare_anchor_analyzers` on your
real model. The `embeddings` analyzer is tested with a stand-in encoder (real `sentence-transformers` weights could not
be downloaded where this was built), so treat its quality as unmeasured.

---

## 7. Adjusting the project scope (`watermarklab/config.py`)

| Setting | Meaning |
|---|---|
| `BASE_MODEL_NAME` | Hugging Face id or local folder of the language model (or env `WATERMARKLAB_MODEL`). |
| `HF_DEVICE`, `HF_DTYPE`, `HF_USE_CHAT_TEMPLATE`, `MODEL_PRESETS` | Device / precision / chat template handling, and the dashboard's model list. |
| `ANCHOR_ANALYZER` | `"rules"`, `"spacy"` or `"embeddings"` (or env `WATERMARKLAB_ANALYZER`). |
| `ANCHOR_SIM_THRESHOLD`, `SPACY_ANCHOR_POS`, `SPACY_MODEL`, `EMBEDDING_MODEL` | Analyzer tuning (strict 0.9 by default; nouns only; model names). |
| `BACKEND` | `"auto"` (HF, else toy), `"hf"`, `"toy"`; or env var `WATERMARKLAB_BACKEND`. |
| `WATERMARK_STRENGTH`, `GREEN_FRACTION` | Basic bias δ and green share γ. |
| `Z_SCORE_THRESHOLD` | How strict the detector is. |
| `BASIC_CONTEXT_WINDOW`, `CONTEXT_AWARE_WINDOW` | Seed window of Method A / B (1 and 4). |
| `ANCHOR_*` | Anchor length, context-layer δ, anchor-layer δ and γ. |
| `ADAPTIVE_*` | δ range, entropy range, feedback target/gain, detector weight floor. |
| `ECC_PAYLOAD_BITS`, `ECC_CRC_BITS`, `ECC_DEFAULT_PAYLOAD` | Payload size (up to 16 bits), checksum size, demo payload. |
| `BENCHMARK_TOKENS` | Text length used in the benchmark (120 so payloads decode fairly). |

To add your own method, add a `MethodSpec` to `watermarklab/methods.py`; the generator, detector,
benchmark and dashboard pick it up automatically.

---

## 8. Honest notes and limitations

- **Offline attacks are simulations.** By default the Paraphrasing, Back-Translation and LLM-Rewriting attacks
  use rule-based fallbacks (synonym swaps, phrase rewrites, word-order changes, deletions). Use
  `use_model=True` / `--real-attacks` for real T5 / MarianMT / flan-t5 attacks (needs internet + PyTorch).
  Real model attacks are usually stronger; expect lower detection rates.
- **Fair synonym evaluation.** The attacker's synonym table (`attacks.py`) is written independently of the
  defender's synonym clusters (`lexicon.py`). Words the defender's clusters do not cover are *not* protected,
  so the Semantic-Anchor gain depends on how many synonyms the analyzer knows. The `spacy` / `embeddings`
  analyzers reduce that dependence on a hand-written table (see section 6 for the measured effect).
- **What was and was not tested for the Hugging Face integration.** `HFBackend` was verified on a real
  `transformers` GPT-2 model (tiny, built locally by `tiny_model.py`): cache-vs-full-pass logits, one-pass entropies,
  special tokens, long inputs, chat templates, and every watermark method end to end. Downloading models from the
  Hugging Face Hub (`distilgpt2`, Qwen, ...) was **not** possible where this was built, so first-download behaviour on
  your network is unverified - `python check_setup.py --model gpt2` tests exactly that on your machine.
- **spaCy analyzer** was tested with the real `en_core_web_md` model. It needs about 20 seconds once per model to build its word
  dictionary for a 50k-token vocabulary. `en_core_web_lg` (more distinct vectors) should group synonyms better; untested here.
- **Re-tokenisation.** The detector re-tokenises text, so on a real LLM a small share of tokens can merge
  differently than they were generated; expect slightly lower no-attack detection than on the toy model.
- **Detection vs AI-text classification.** The statistical detector tests for *this key's watermark*, and the
  ML classifier is trained on your own labelled examples. They are not general "is this AI-written" detectors.
- **Security.** Watermarks keyed by a single secret are not proof against an attacker who can query the
  detector many times; keep `SECRET_KEY` private and change it for real use.

---

## 9. Common problems

| Problem | Fix |
|---|---|
| `pip install` fails on `sentencepiece` | Install build tools: Windows -> "Visual C++ Build Tools"; Mac -> `xcode-select --install`; Linux -> `sudo apt install build-essential` |
| `[E050] Can't find model 'en_core_web_md'` | `python -m spacy download en_core_web_md` |
| `OverflowError: Python int too large` when loading a spaCy model | Known bug in the newest `preshed` package; fix: `pip install "preshed==3.0.12"` |
| Warning "Falling back to the OFFLINE TOY language model" | PyTorch/transformers not installed, or no internet for the first model download. Install them and re-run, or ignore it for testing. |
| Model download slow / times out | Re-run; Hugging Face resumes partial downloads. |
| `streamlit: command not found` | Activate your virtual environment, then `pip install -r requirements.txt`. |
| Payload is not recovered | Use >= 100 tokens (ideally 120-200); very heavy rewriting can destroy too many votes. |
| Out of memory during generation | Lower `max_new_tokens` in the dashboard or `MAX_NEW_TOKENS` / `BENCHMARK_TOKENS` in `config.py`. |
| Want to start fresh | Delete the contents of `results/` and re-run. |

---

## 10. Project mapping (for your report)

| Synopsis component | Code location |
|---|---|
| Watermark Generator (Methods A-D) | `watermarklab/generator.py`, `scheme.py`, `methods.py` |
| Hybrid Statistical / ML Detector | `watermarklab/detector.py` |
| Attack / Robustness Engine | `watermarklab/attacks.py` |
| Analytics Dashboard | `app.py` |
| Benchmark / evaluation pipeline | `watermarklab/evaluate.py` |
| Basic statistical watermark (Method A) | `methods.py` -> `basic` (window = 1) |
| Context-aware watermark (Method B) | `methods.py` -> `context` (window = 4) |
| **New: Semantic-Anchor Watermark Recovery** | `methods.py` -> `anchor`; `lexicon.py`; `scheme.py`; `detector.py::_detect_greenlist` |
| **Upgrade A: Hugging Face integration** | `backend.py::HFBackend`, `load_backend`; `tiny_model.py`; `tests/test_hf_backend.py` |
| **Upgrade B: spaCy / embedding anchors** | `semantic.py`; `scheme.py` (uses the analyzer); `evaluate.py::compare_anchor_analyzers`; `tests/test_semantic.py` |
| **New: Adaptive Watermark Strength** | `methods.py` -> `adaptive`; `scheme.py::adaptive_delta`, `detector_weights` |
| **New: Error-Correcting Watermark** | `methods.py` -> `ecc`; `ecc.py`; `detector.py::_detect_ecc` |
| All three combined | `methods.py` -> `full` |
