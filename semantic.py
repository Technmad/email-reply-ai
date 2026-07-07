"""
semantic.py

Optional sentence-embedding backend shared by the generator (semantic retrieval
of similar past emails) and the evaluator (semantic relevance metric).

Model: sentence-transformers/all-MiniLM-L6-v2 - small (~90MB), runs LOCALLY on
CPU, free, no API key. One model powers both jobs.

DESIGN: this module degrades gracefully. If `sentence-transformers` isn't
installed, `available()` returns False and callers fall back to TF-IDF, so the
whole pipeline still runs with zero extra setup. Installing the package
transparently upgrades both retrieval quality and the relevance metric to
semantic (embedding-based) similarity, which - unlike lexical TF-IDF - credits
valid paraphrases that use different words to say the same thing.

The model is loaded lazily and cached on first use, so importing this module is
cheap and there's no cost unless semantic mode is actually exercised.
"""

import os

# Quiet the (harmless) Hugging Face Hub progress bars and advisory warnings so
# the pipeline's own output stays readable. Set before importing the library.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_available = None


def available():
    """True iff sentence-transformers is importable. Cached after first check."""
    global _available
    if _available is None:
        try:
            import sentence_transformers  # noqa: F401
            _available = True
        except Exception:
            _available = False
    return _available


def get_model():
    """Lazily load and cache the embedding model."""
    global _model
    if _model is None:
        import logging
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts):
    """Embed a list of strings into L2-normalized vectors (so a plain dot
    product equals cosine similarity)."""
    model = get_model()
    return model.encode(list(texts), normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)


def cosine_pair(a, b):
    """Cosine similarity between two strings, in [0, 1] (clamped)."""
    vecs = embed([a, b])
    sim = float(vecs[0] @ vecs[1])
    return max(0.0, min(1.0, sim))
