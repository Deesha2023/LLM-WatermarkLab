"""
config.py
---------
Every tunable setting for LLM-WatermarkLab lives here.
"""

# --------------------------------------------------------------------------
# Model / backend
# --------------------------------------------------------------------------
import os as _os

# ---- Hugging Face Transformers integration --------------------------------
# Any causal language model from the Hugging Face Hub (or a local folder) works.
# Change it here, or without editing code:  WATERMARKLAB_MODEL=gpt2 python run_demo.py
BASE_MODEL_NAME = _os.environ.get("WATERMARKLAB_MODEL", "distilgpt2")
BACKEND = _os.environ.get("WATERMARKLAB_BACKEND", "auto")
                                    # "auto" = try Hugging Face, fall back to the offline toy LM
                                    # "hf"   = Hugging Face only (raise if unavailable)
                                    # "toy"  = offline toy language model only (tests / no internet)
HF_DEVICE = "auto"                  # "auto" (cuda > mps > cpu), or "cpu" / "cuda" / "mps"
HF_DTYPE = "auto"                   # "auto" (float16 on GPU, float32 otherwise), or "float32"/"float16"/"bfloat16"
HF_USE_CHAT_TEMPLATE = "auto"       # "auto" = wrap the prompt in the chat template for *-Instruct / *-Chat
                                    # models; True / False to force it
HF_LOCAL_FILES_ONLY = _os.environ.get("HF_HUB_OFFLINE", "0") == "1"   # never touch the network
# Handy presets shown in the dashboard's model picker (label -> Hugging Face id or local folder).
MODEL_PRESETS = {
    "distilgpt2  (82M - fastest, default)": "distilgpt2",
    "gpt2  (124M)": "gpt2",
    "Qwen2.5-0.5B-Instruct  (0.5B - much better text)": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama-1.1B-Chat  (1.1B)": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}
MAX_NEW_TOKENS = 80
TEMPERATURE = 0.9
TOP_K = 50
SEED = 1234                         # makes generation reproducible

# --------------------------------------------------------------------------
# Core watermark (green-list) parameters
# --------------------------------------------------------------------------
SECRET_KEY = "llm-watermarklab-secret-key"
WATERMARK_STRENGTH = 2.0            # delta: logit bonus given to green tokens
GREEN_FRACTION = 0.5                # gamma: share of vocabulary that is "green"
Z_SCORE_THRESHOLD = 4.0             # z above this => "watermarked"

BASIC_CONTEXT_WINDOW = 1            # Method A: seed on the previous 1 token
CONTEXT_AWARE_WINDOW = 4            # Method B (proposed): seed on previous 4 tokens

# --------------------------------------------------------------------------
# Feature 1: Semantic-Anchor Watermark Recovery
# --------------------------------------------------------------------------
ANCHOR_MIN_LEN = 4                  # a word needs >= this many letters to be an anchor
ANCHOR_GREEN_FRACTION = 0.5         # gamma of the context-seeded layer
ANCHOR_LAYER_DELTA = 1.0            # extra bias on "green" anchor words (context-free layer)
ANCHOR_LAYER_GAMMA = 0.5            # share of anchor-word clusters that are green in that layer
ANCHOR_CONTEXT_DELTA = 2.0          # bias of the context-seeded layer in the anchor method

# ---- how anchors / synonyms are detected (see watermarklab/semantic.py) -----
ANCHOR_ANALYZER = _os.environ.get("WATERMARKLAB_ANALYZER", "rules")
                                    # "rules"      hand-written synonym table (offline, default)
                                    # "spacy"      spaCy POS tags + lemmas + word vectors
                                    # "embeddings" sentence-transformers word embeddings
ANCHOR_SIM_THRESHOLD = 0.9          # cosine similarity above which two words count as synonyms
                                    # (high on purpose: loose merging made detection WORSE in our tests)
SPACY_ANCHOR_POS = ("NOUN", "PROPN")   # parts of speech that count as anchors. Nouns survive paraphrasing best
                                    # (measured: nouns-only beat noun+verb+adjective+adverb, see README)
SPACY_MODEL = "en_core_web_md"      # needs word vectors: _md or _lg (NOT _sm)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# Feature 2: Adaptive Watermark Strength
# --------------------------------------------------------------------------
ADAPTIVE_DELTA_MIN = 0.2            # bias on very predictable (low-entropy) steps
ADAPTIVE_DELTA_MAX = 3.0            # bias on open-ended (high-entropy) steps
ADAPTIVE_ENTROPY_LOW = 0.6          # entropy (nats) at/below which we use DELTA_MIN
ADAPTIVE_ENTROPY_HIGH = 3.0         # entropy (nats) at/above which we use DELTA_MAX
ADAPTIVE_FEEDBACK_TARGET = 0.70     # desired running share of tokens that landed in the target set
ADAPTIVE_FEEDBACK_GAIN = 1.0        # how hard to push when the running share falls behind
ADAPTIVE_WEIGHT_FLOOR = 0.15        # detector: minimum weight of a low-entropy token

# --------------------------------------------------------------------------
# Feature 3: Error-Correcting Watermark (multi-bit payload)
# --------------------------------------------------------------------------
ECC_PAYLOAD_BITS = 8                # bits of hidden message (e.g. an author / model ID)
ECC_DEFAULT_PAYLOAD = 0b10110010    # payload used by the demo and benchmark
ECC_CRC_BITS = 4                    # integrity checksum appended before encoding
ECC_MIN_TOKENS = 100                # recommended minimum text length for reliable decoding

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
RESULTS_DIR = "results"
PROMPTS_FILE = "data/prompts.txt"
ML_CLASSIFIER_PATH = "results/ml_classifier.joblib"

# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
BENCHMARK_TOKENS = 120              # long enough for the payload (ECC) methods to be fair
