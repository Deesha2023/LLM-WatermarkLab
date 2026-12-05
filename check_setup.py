"""
check_setup.py - "Is my computer ready?"  Run this first:

    python check_setup.py                 # checks packages, the language model, and the anchor analyzers
    python check_setup.py --model gpt2    # also test-loads a specific Hugging Face model
    python check_setup.py --offline       # builds a tiny local model: proves the Hugging Face code works
                                          #   even without internet

It prints a plain-English list of what works and the exact command to fix anything that does not.
"""

import argparse
import importlib
import sys

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[ -- ]"


def check_pkg(name, pip_name=None, needed=True):
    try:
        mod = importlib.import_module(name)
        print(f"{OK} {name} {getattr(mod, '__version__', '')}")
        return True
    except Exception as exc:
        tag = BAD if needed else WARN
        print(f"{tag} {name} not available ({type(exc).__name__}) -> pip install {pip_name or name}"
              + ("" if needed else "   (optional)"))
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Hugging Face id or folder to test-load")
    ap.add_argument("--offline", action="store_true", help="build + load a tiny local model (no internet)")
    args = ap.parse_args()

    print(f"Python {sys.version.split()[0]}\n\n== Packages ==")
    core = all(check_pkg(n) for n in ("numpy", "pandas", "scipy", "sklearn", "joblib"))
    ui = check_pkg("streamlit", needed=False) & check_pkg("plotly", needed=False)
    have_hf = check_pkg("torch", needed=False) & check_pkg("transformers", needed=False)
    check_pkg("spacy", needed=False)
    check_pkg("sentence_transformers", "sentence-transformers", needed=False)

    print("\n== Language model (Feature 1: Hugging Face Transformers) ==")
    from watermarklab import config
    from watermarklab.backend import HFBackend, load_backend
    if not have_hf:
        print(f"{WARN} torch/transformers missing -> the project will use the OFFLINE toy model "
              "(fine for learning; install them for real text):  pip install torch transformers")
    if args.offline:
        if have_hf:
            from watermarklab.tiny_model import build_tiny_model
            path = build_tiny_model()
            b = load_backend(path, kind="hf")
            print(f"{OK} tiny local Hugging Face model works: {b.describe()}")
        else:
            print(f"{BAD} --offline needs torch + transformers")
    target = args.model or config.BASE_MODEL_NAME
    if have_hf and (args.model or not args.offline):
        try:
            print(f"Loading '{target}' (first time downloads it; please wait)...")
            b = HFBackend(target)
            print(f"{OK} loaded: {b.describe()}")
        except Exception as exc:
            print(f"{BAD} could not load '{target}': {exc}\n       Check the name / your internet, or use "
                  "--offline to test the code without internet.")

    print("\n== Anchor analyzers (Feature 2: semantic-anchor detection) ==")
    from watermarklab.semantic import available_analyzers
    for name, (ok, note) in available_analyzers().items():
        print(f"{OK if ok else WARN} {name:11s} {note}")
    if not available_analyzers()["spacy"][0]:
        print("       To enable spaCy:  pip install spacy && python -m spacy download en_core_web_md")

    print("\n== Summary ==")
    if core:
        print(f"{OK} core project works" + (" - dashboard ready" if ui else " (dashboard needs: pip install streamlit plotly)"))
    else:
        print(f"{BAD} install the core packages first:  pip install -r requirements.txt")
    print("Next:  python run_demo.py --quick      or      streamlit run app.py")


if __name__ == "__main__":
    main()
