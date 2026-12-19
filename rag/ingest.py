"""Load PDFs / text notes and split them into chunks with citation metadata.

Metadata per chunk: title, authors, year, species, source_type, source_file,
page, chunk_index.

* ``.txt`` / ``.md``: optional header block at the top (blank line ends it)::

      Title: ...
      Authors: ...
      Year: 2021
      Species: budgie, cockatiel      (or "all")
      Source-Type: research | curated_note

* ``.pdf``: optional sidecar ``<name>.meta.json`` with the same keys. Without
  it, the title comes from the filename and authors/year are "Unknown".
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import SPECIES

SUPPORTED = {".pdf", ".txt", ".md"}
_HEADER_KEYS = {"title", "authors", "year", "species", "source_type"}
_ALIASES = {
    "budgerigar": "budgie", "parakeet": "ringneck", "ring_necked_parakeet": "ringneck",
    "indian_ringneck": "ringneck", "java": "java_sparrow", "zebra_finch": "finch",
    "society_finch": "finch", "lovebirds": "lovebird", "cockatiels": "cockatiel",
}


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split ``text`` into overlapping windows of ~``size`` words."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def parse_header(text: str) -> tuple[dict, str]:
    """Split an optional ``Key: value`` header block from the body."""
    meta: dict[str, str] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines) and lines[i].strip():
        m = re.match(r"^\s*([A-Za-z_ -]+):\s*(.*)$", lines[i])
        key = m.group(1).strip().lower().replace("-", "_").replace(" ", "_") if m else ""
        if key not in _HEADER_KEYS:
            return {}, text
        meta[key] = m.group(2).strip()
        i += 1
    return meta, "\n".join(lines[i:]).strip()


def _normalise_species(raw: str | None) -> str:
    if not raw:
        return "all"
    keys = []
    for part in re.split(r"[,;|]", raw):
        key = part.strip().lower().replace("-", "_").replace(" ", "_")
        key = _ALIASES.get(key, key)
        if key == "all":
            return "all"
        if key in SPECIES and key not in keys:
            keys.append(key)
    return ",".join(keys) or "all"


def _year(raw) -> int:
    m = re.search(r"\d{4}", str(raw or ""))
    return int(m.group()) if m else 0


def _build_meta(path: Path, raw: dict, default_type: str) -> dict:
    stype = str(raw.get("source_type", default_type)).lower()
    return {
        "title": raw.get("title") or path.stem.replace("_", " ").replace("-", " ").title(),
        "authors": raw.get("authors") or "Unknown",
        "year": _year(raw.get("year")),
        "species": _normalise_species(raw.get("species")),
        "source_type": "research" if stype.startswith(("research", "paper")) else "curated_note",
        "source_file": path.name,
    }


def _read_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader  # lazy import

    return [(page.extract_text() or "") for page in PdfReader(str(path)).pages]


def _make_chunks(meta: dict, page: int, text: str, size: int, overlap: int, start_idx: int) -> list[Chunk]:
    out = []
    for offset, piece in enumerate(split_words(text, size, overlap)):
        idx = start_idx + offset
        cid = hashlib.sha1(f"{meta['source_file']}|{page}|{idx}".encode()).hexdigest()[:16]
        out.append(Chunk(cid, piece, {**meta, "page": page, "chunk_index": idx}))
    return out


def load_corpus(papers_dir: Path, chunk_words: int = 220, overlap: int = 40) -> tuple[list[Chunk], list[str], int]:
    """Return ``(chunks, warnings, n_files)`` for every supported file under ``papers_dir``."""
    chunks: list[Chunk] = []
    warnings: list[str] = []
    files = [
        p for p in sorted(Path(papers_dir).rglob("*"))
        if p.suffix.lower() in SUPPORTED and not p.name.lower().startswith("readme")
    ]
    for path in files:
        try:
            if path.suffix.lower() == ".pdf":
                sidecar = path.with_suffix(".meta.json")
                raw = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
                meta = _build_meta(path, {k.lower(): v for k, v in raw.items()}, "research")
                n_before = len(chunks)
                for page_no, text in enumerate(_read_pdf_pages(path), start=1):
                    chunks += _make_chunks(meta, page_no, text, chunk_words, overlap, len(chunks) - n_before)
                if len(chunks) == n_before:
                    warnings.append(f"{path.name}: no extractable text (scanned PDF? try OCR first)")
            else:
                raw, body = parse_header(path.read_text(encoding="utf-8"))
                meta = _build_meta(path, raw, "curated_note")
                chunks += _make_chunks(meta, 0, body, chunk_words, overlap, 0)
        except Exception as exc:  # keep ingesting other files
            warnings.append(f"{path.name}: skipped ({exc})")
    return chunks, warnings, len(files)
