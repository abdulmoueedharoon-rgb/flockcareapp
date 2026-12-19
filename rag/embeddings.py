"""Dependency-free hashing embeddings for Chroma.

Why: Chroma's default ONNX model must download files at runtime and crashed on
Streamlit Cloud. This embedder needs no model, no download and almost no RAM.
It is lexical (shared words and word pairs after light stemming), which suits a
small, focused corpus. To get semantic matching later, swap in a model-based
embedding function in ``VectorStore.collection``.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

try:  # lets this module be imported (and tested) without chromadb installed
    from chromadb import EmbeddingFunction
except ImportError:  # pragma: no cover
    EmbeddingFunction = object

DIM = 2048
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be been but by can did do does for from had has have he her his how i if in "
    "into is it its just me my no not of on or our out she so than that the their them then there "
    "these they this those to too up us was we were what when where which who why will with would "
    "you your very also more most some any about after before again all am being both each few "
    "get got him off once only other over own same should such through under until while bird birds pet pets".split()
)
_SYNONYMS = {"pick": "pluck", "puff": "fluff", "ruffl": "fluff", "pant": "pant", "vomit": "regurgitat", "throw": "regurgitat"}
_DOUBLES = set("bdgmnprt")


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            if suffix in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2] and word[-1] in _DOUBLES:
                word = word[:-1]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return _SYNONYMS.get(word, word)


def _terms(text: str) -> list[str]:
    words = [_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP and len(w) > 1]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def embed_text(text: str, dim: int = DIM) -> list[float]:
    """Signed feature-hashing of unigrams and bigrams, L2-normalised."""
    vec = [0.0] * (dim + 1)  # last slot is reserved for empty text (avoids zero vectors)
    for term, count in Counter(_terms(text)).items():
        h = int(hashlib.md5(term.encode()).hexdigest()[:8], 16)
        weight = (1.0 + math.log(count)) * (0.6 if "_" in term else 1.0)
        vec[h % dim] += weight if (h >> 20) & 1 else -weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        vec[dim] = 1.0
        return vec
    return [v / norm for v in vec]


class HashingEmbeddingFunction(EmbeddingFunction):
    """Chroma-compatible embedding function (``__call__(input) -> vectors``)."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim

    def __call__(self, input):  # noqa: A002 - name required by Chroma
        return [embed_text(t, self.dim) for t in input]

    @staticmethod
    def name() -> str:
        return "flockcare_hashing"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(**config)

    @staticmethod
    def default_space() -> str:
        return "cosine"

    @staticmethod
    def supported_spaces() -> list[str]:
        return ["cosine", "l2", "ip"]
