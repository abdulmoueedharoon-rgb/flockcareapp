"""Central configuration for FlockCare.

Loads settings from environment variables (``.env``) or Streamlit secrets,
and exposes UI constants (species, age stages, climate contexts).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent

# key -> display name. Keys are used in document metadata ("species: budgie, cockatiel").
SPECIES: dict[str, str] = {
    "budgie": "Budgerigar (budgie)",
    "cockatiel": "Cockatiel",
    "lovebird": "Lovebird",
    "ringneck": "Indian ring-necked parakeet",
    "finch": "Finch (zebra, society, etc.)",
    "java_sparrow": "Java sparrow",
}

AGE_STAGES: list[str] = [
    "Unknown",
    "Fledgling / chick (under ~4 months)",
    "Juvenile (~4-12 months)",
    "Adult (1-6 years)",
    "Senior (6+ years; finches/budgies ~5+)",
]

CLIMATES: dict[str, str] = {
    "normal": "Mild / normal weather",
    "summer": "Summer heat (hot, dry or humid)",
    "monsoon": "Monsoon (high humidity, damp)",
    "winter": "Winter (cold nights, drafts, heaters, smog)",
}


def _get(key: str, default: str = "") -> str:
    """Read ``key`` from the environment, then Streamlit secrets, then ``default``."""
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets.get(key, default))
    except Exception:  # no secrets file / not running in Streamlit
        return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    papers_dir: Path
    chroma_dir: Path
    collection_name: str
    chunk_words: int
    chunk_overlap: int
    top_k: int
    strong_score: float  # cosine similarity needed to treat a chunk as a strong match
    weak_score: float  # below this a chunk is considered "no match"
    request_timeout: int



@lru_cache(maxsize=1)
def load_settings() -> Settings:
    return Settings(
        groq_api_key=_get("GROQ_API_KEY"),
        groq_model=_get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        papers_dir=Path(_get("FLOCKCARE_PAPERS_DIR", str(BASE_DIR / "data" / "papers"))),
        chroma_dir=Path(_get("FLOCKCARE_CHROMA_DIR", str(BASE_DIR / "data" / "chroma"))),
        collection_name=_get("FLOCKCARE_COLLECTION", "flockcare_hash_v1"),
        chunk_words=int(_get("CHUNK_WORDS", "220")),
        chunk_overlap=int(_get("CHUNK_OVERLAP", "40")),
        top_k=int(_get("TOP_K", "5")),
        strong_score=float(_get("STRONG_SCORE", "0.15")),
        weak_score=float(_get("WEAK_SCORE", "0.08")),
        request_timeout=int(_get("LLM_TIMEOUT", "60")),
    )
