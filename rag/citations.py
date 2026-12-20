"""Citation formatting, evidence tagging and anti-hallucination checks.

The LLM proposes labels and source numbers; this module *verifies* them against
what was actually retrieved, so the UI never shows a citation that doesn't exist.
"""
from __future__ import annotations

import json
import re

from config import Settings
from rag.vector_store import RetrievedChunk

RESEARCH, GENERAL, UNCERTAIN = "research", "general", "uncertain"
LABEL_DISPLAY = {
    RESEARCH: ("🔬", "Research-backed"),
    GENERAL: ("📘", "General avian knowledge"),
    UNCERTAIN: ("⚠️", "Uncertain / needs vet"),
}
SECTIONS = ("likely_meaning", "immediate_check", "what_to_do_today", "red_flags")
DEFAULT_RED_FLAGS = [
    "Open-beak breathing, tail bobbing at rest, or wheezing/clicking sounds",
    "Sitting fluffed up on the cage floor, unable to perch, or unresponsive",
    "Not eating or drinking for ~12-24 hours (small birds decline fast)",
    "Blood, repeated vomiting, seizures, or straining with no droppings",
]


def assess_evidence(hits: list[RetrievedChunk], settings: Settings) -> tuple[str, list[RetrievedChunk]]:
    """Return ``(level, relevant_chunks)``; level is research | general | none."""
    relevant = [h for h in hits if h.score >= settings.weak_score]
    if not relevant:
        return "none", []
    if any(h.score >= settings.strong_score and h.metadata.get("source_type") == "research" for h in relevant):
        return RESEARCH, relevant
    return GENERAL, relevant


def format_citation(chunk: RetrievedChunk, n: int) -> str:
    m = chunk.metadata
    page = f", p.{m['page']}" if m.get("page") else ""
    return f"[S{n}] {m.get('title', 'Untitled')} - {m.get('source_file', '?')}{page}, chunk {m.get('chunk_index', '?')}"


def _repair(text: str) -> str:
    """Fix common model slips: smart quotes, // comments, trailing commas."""
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"(?m)^\s*//.*$", "", text)
    text = re.sub(r'(?<=[,\[\]{}])[ \t]*//[^\n"]*$', "", text, flags=re.M)
    return re.sub(r",\s*([}\]])", r"\1", text)


def parse_response(raw: str) -> dict | None:
    """Extract the JSON object from a model reply (tolerates code fences and small slips)."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    body = text[start:end + 1]
    for candidate in (body, _repair(body)):
        try:
            data = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            continue
        return data if isinstance(data, dict) else None
    return None


def _to_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_response(data: dict, chunks: list[RetrievedChunk], level: str, force_urgent: bool = False) -> dict:
    """Validate labels/sources against retrieved chunks and fill safety defaults.

    Rules: invalid source numbers are dropped; "research" requires a cited
    research-type chunk (else downgraded to "general"); with no corpus match no
    citations are kept at all.
    """
    has_ctx = level != "none" and bool(chunks)
    cited: set[int] = set()
    card: dict = {}
    for section in SECTIONS:
        items = []
        for raw in data.get(section) or []:
            raw = {"text": raw} if isinstance(raw, str) else raw
            if not isinstance(raw, dict) or not str(raw.get("text", "")).strip():
                continue
            label = str(raw.get("label", "")).lower()
            label = label if label in LABEL_DISPLAY else UNCERTAIN
            srcs_raw = raw.get("sources") if isinstance(raw.get("sources"), list) else []
            srcs = sorted({n for s in srcs_raw if (n := _to_int(s)) and 1 <= n <= len(chunks)}) if has_ctx else []
            if label == RESEARCH and not any(chunks[n - 1].metadata.get("source_type") == "research" for n in srcs):
                label = GENERAL
            cited.update(srcs)
            items.append({"text": str(raw["text"]).strip(), "label": label, "sources": srcs})
        card[section] = items
    if not card["red_flags"]:
        card["red_flags"] = [{"text": t, "label": GENERAL, "sources": []} for t in DEFAULT_RED_FLAGS]
    urgency = data.get("vet_urgency") if data.get("vet_urgency") in ("routine", "soon", "urgent") else "routine"
    card["vet_urgency"] = "urgent" if force_urgent else urgency
    card["corpus_match"] = has_ctx
    card["cited"] = sorted(cited)
    return card


def source_cards(chunks: list[RetrievedChunk], cited: list[int]) -> list[dict]:
    """Data for the expandable Sources panel (cited sources first)."""
    cards = []
    for n, c in enumerate(chunks, start=1):
        m = c.metadata
        by = f"{m.get('authors', 'Unknown')}" + (f" ({m['year']})" if m.get("year") else "")
        cards.append({
            "n": n, "citation": format_citation(c, n), "by": by, "score": round(c.score, 2),
            "type": "Research paper" if m.get("source_type") == "research" else "Curated care note",
            "snippet": c.text[:350] + ("…" if len(c.text) > 350 else ""), "cited": n in cited,
        })
    return sorted(cards, key=lambda x: (not x["cited"], x["n"]))
