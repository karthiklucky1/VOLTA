"""
VOLTA Embedding Layer
─────────────────────
Provides a single `embed(text)` call that auto-selects the best available
backend in priority order:

  1. fastembed   — ONNX-based, ~10 ms cold start, no GPU needed
                   pip install fastembed
  2. sentence-transformers — PyTorch, richer models, slower cold start
                   pip install sentence-transformers
  3. mock        — seeded deterministic RNG, same text → same vector
                   (zero dependencies, but NOT semantically meaningful)

The active backend is logged once at import time.
Call `embed()` for a single text or `embed_batch()` for efficiency.
Call `cosine(a, b)` for similarity — it handles normalisation.

Usage
─────
    from utils.embeddings import embed, cosine

    sim = cosine(embed("Berlin"), embed("capital city of Germany"))
    # → 0.83 with fastembed/ST, ~random with mock
"""

from __future__ import annotations

import math
import hashlib
import random
import os
from typing import List

from utils.logging import get_logger

log = get_logger("utils.embeddings")

# ---------------------------------------------------------------------------
# Backend detection — tried once at module load, result cached
# ---------------------------------------------------------------------------

_FASTEMBED_MODEL  = "BAAI/bge-small-en-v1.5"   # 33 MB ONNX, dim=384
_ST_MODEL         = "all-MiniLM-L6-v2"           # 80 MB PyTorch, dim=384
_MOCK_DIM         = 384                           # match real dims for drop-in swap

_backend: str = "mock"
_dim: int     = _MOCK_DIM
_ALLOW_DOWNLOADS = os.getenv("VOLTA_EMBEDDINGS_ALLOW_DOWNLOAD", "0").strip().lower() in {"1", "true", "yes"}


def _has_local_sentence_transformer() -> bool:
    model_slug = _ST_MODEL.replace("/", "_")
    candidates = [
        os.path.expanduser(f"~/.cache/torch/sentence_transformers/{model_slug}"),
        os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"),
    ]
    return any(os.path.exists(path) for path in candidates)


def _try_fastembed() -> bool:
    """Return True and warm up the model if fastembed is importable."""
    global _backend, _dim, _fe_model
    try:
        from fastembed import TextEmbedding  # type: ignore
        _fe_model = TextEmbedding(model_name=_FASTEMBED_MODEL)
        # Warm-up embed to confirm the model actually loaded
        list(_fe_model.embed(["warmup"]))
        _backend = "fastembed"
        _dim = 384
        log.info(f"Embeddings: backend=fastembed  model={_FASTEMBED_MODEL}  dim={_dim}")
        return True
    except Exception as exc:
        log.debug(f"Embeddings: fastembed unavailable ({exc})")
        return False


def _try_sentence_transformers() -> bool:
    """Return True and warm up the model if sentence-transformers is available."""
    global _backend, _dim, _st_model
    if not _ALLOW_DOWNLOADS and not _has_local_sentence_transformer():
        log.debug("Embeddings: skipping sentence-transformers (no local model cache)")
        return False
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        # Avoid hanging startup on blocked Hugging Face downloads. Operators can
        # opt in explicitly once the model is cached or outbound access is allowed.
        _st_model = SentenceTransformer(
            _ST_MODEL,
            local_files_only=not _ALLOW_DOWNLOADS,
        )
        _st_model.encode(["warmup"])
        _backend = "sentence_transformers"
        _dim = _st_model.get_sentence_embedding_dimension()
        log.info(f"Embeddings: backend=sentence_transformers  model={_ST_MODEL}  dim={_dim}")
        return True
    except Exception as exc:
        log.debug(f"Embeddings: sentence-transformers unavailable ({exc})")
        return False


# Module-level initialisation
_fe_model  = None
_st_model  = None

if not _try_fastembed():
    if not _try_sentence_transformers():
        log.warning(
            "Embeddings: no semantic backend found — falling back to mock. "
            "Semantic similarity scores will NOT be meaningful. "
            "Install fastembed:  pip install fastembed"
        )
        _backend = "mock"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def backend() -> str:
    """Return the active backend name: 'fastembed' | 'sentence_transformers' | 'mock'."""
    return _backend


def dim() -> int:
    """Return the embedding dimension for the active backend."""
    return _dim


def embed(text: str) -> List[float]:
    """
    Embed a single text string.
    Returns a unit-normalised float vector of length `dim()`.
    """
    if not text or not text.strip():
        return [0.0] * _dim

    if _backend == "fastembed" and _fe_model is not None:
        vecs = list(_fe_model.embed([text]))
        return _to_list(vecs[0])

    if _backend == "sentence_transformers" and _st_model is not None:
        vec = _st_model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    return _mock_embed(text, _dim)


def embed_batch(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts efficiently (batched where the backend supports it).
    Returns one normalised vector per input text.
    """
    if not texts:
        return []

    if _backend == "fastembed" and _fe_model is not None:
        vecs = list(_fe_model.embed(texts))
        return [_to_list(v) for v in vecs]

    if _backend == "sentence_transformers" and _st_model is not None:
        vecs = _st_model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vecs]

    return [_mock_embed(t, _dim) for t in texts]


def cosine(a: List[float], b: List[float]) -> float:
    """
    Cosine similarity between two vectors.
    Handles unnormalised vectors safely.
    Returns a value in [-1.0, 1.0]; typically 0..1 for sentence embeddings.
    """
    if len(a) != len(b):
        raise ValueError(f"Dimension mismatch: {len(a)} vs {len(b)}")
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x * x for x in a))
    nb   = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Convenience wrapper: embed two texts, return cosine similarity.
    Use this in decision/layer.py instead of the current mock approach.
    """
    if not text_a or not text_b:
        return 0.0
    return cosine(embed(text_a), embed(text_b))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_list(vec) -> List[float]:
    """Convert numpy array or similar to plain Python list."""
    try:
        return vec.tolist()
    except AttributeError:
        return list(vec)


def _mock_embed(text: str, d: int) -> List[float]:
    """
    Deterministic mock embedding — seeded from text hash.
    Guarantees same text → same vector, but cosine similarities
    between different texts are semantically meaningless.
    """
    seed = int(hashlib.md5(text.lower().encode()).hexdigest(), 16) % (2 ** 31)
    rng  = random.Random(seed)
    raw  = [rng.gauss(0, 1) for _ in range(d)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]
