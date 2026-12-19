"""FlockCare - thin Streamlit UI: one-screen dashboard with chat input, selectors and source drawer."""
from __future__ import annotations

import streamlit as st

from config import AGE_STAGES, CLIMATES, SPECIES, load_settings
from llm.base import LLMError
from llm.factory import get_llm
from prompts.behavior_system import SYSTEM_PROMPT, build_user_prompt, detect_urgent
from rag.citations import assess_evidence, normalize_response, parse_response, source_cards
from rag.vector_store import VectorStore

st.set_page_config(page_title="FlockCare", page_icon="🦜", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    "<style>.block-container{padding-top:1.2rem;padding-bottom:6rem;max-width:1100px}"
    "[data-testid=stVerticalBlockBorderWrapper] p{margin-bottom:.3rem}</style>",
    unsafe_allow_html=True,
)

DISCLAIMER = (
    "FlockCare is educational, not a diagnosis. It cannot replace a licensed avian veterinarian. "
    "Birds hide illness until they are very sick, so if you are worried, contact a vet today."
)
QUICK_PROMPTS = {
    "🪶 Fluffed & quiet": "My bird is fluffed up, quiet and sleepy most of the day.",
    "🐦 Tail bobbing": "My bird's tail bobs up and down while it sits.",
    "🍽️ Regurgitating": "My bird bobs its head and then regurgitates food.",
    "✂️ Plucking": "My bird is plucking its own feathers.",
}
MARKS = {"research": "🔬 ", "uncertain": "⚠️ "}  # general knowledge needs no label


@st.cache_resource(show_spinner="Loading knowledge base…")
def init_store():
    store = VectorStore(load_settings())
    return store, store.ensure_indexed()


@st.cache_resource
def init_llm():
    return get_llm(load_settings())


def items_md(items: list[dict]) -> str:
    lines = []
    for it in items:
        refs = " ".join(f"`S{n}`" for n in it["sources"]) if it["label"] == "research" else ""
        lines.append(f"- {MARKS.get(it['label'], '')}{it['text']} {refs}".rstrip())
    return "\n".join(lines)


def box(title: str, items: list[dict]) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(items_md(items))


def render_answer(h: dict) -> None:
    """Render one question + answer as a compact 2x2 dashboard."""
    st.markdown(f"**You asked:** {h['q']}")
    if h.get("error"):
        if h["urgent"]:
            st.error("🚨 Your description sounds urgent. Please contact an avian vet now.")
        st.error(f"The AI service didn't respond. {h['error']}")
        return
    card, level = h["card"], h["level"]
    if h["urgent"] or card["vet_urgency"] == "urgent":
        st.error("🚨 **Possible emergency.** Contact an avian-experienced vet now. Keep your bird quiet and handle it as little as possible.")
    elif card["vet_urgency"] == "soon":
        st.warning("🩺 See a vet within 24-48 hours.")

    left, right = st.columns(2)
    with left:
        box("🧭 Likely Meaning", card["likely_meaning"])
        box("✅ What to Do Today", card["what_to_do_today"])
    with right:
        box("🔎 Immediate Check", card["immediate_check"])
        st.error("**🚩 Red Flags (urgent avian vet)**\n\n" + items_md(card["red_flags"]))

    used = [i for sec in ("likely_meaning", "immediate_check", "what_to_do_today", "red_flags") for i in card[sec]]
    legend = []
    if any(i["label"] == "research" for i in used):
        legend.append("🔬 research-backed")
    if any(i["label"] == "uncertain" for i in used):
        legend.append("⚠️ uncertain / needs vet")
    note = "No matching sources found, so this is general knowledge only." if level == "none" else "General guidance from curated notes and papers."
    st.caption(" · ".join([note, *legend]))
    if h["sources"]:
        with st.expander(f"📚 Sources ({len(h['sources'])})"):
            for s in h["sources"]:
                st.markdown(f"**{s['citation']}**  \n{s['type']} · {s['by']}")
                st.caption(s["snippet"])


def answer(question: str, species: str, age: str, climate: str, heat: bool, earlier: list[str]) -> dict:
    settings, (store, _) = load_settings(), init_store()
    llm = init_llm()
    hits = store.search(question + (" heat stress" if heat else ""), species=species)
    level, relevant = assess_evidence(hits, settings)
    urgent = detect_urgent(question)
    prompt = build_user_prompt(question, species, age, climate, heat, relevant, level, earlier)
    raw = llm.generate(SYSTEM_PROMPT, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=1500)
    data = parse_response(raw) or {"likely_meaning": [{"text": raw[:600], "label": "uncertain"}]}
    card = normalize_response(data, relevant, level, force_urgent=urgent)
    return {"card": card, "sources": source_cards(relevant, card["cited"]), "level": level, "urgent": urgent}


# ---------------------------------------------------------------- header + bird details
st.markdown(
    "#### 🦜 FlockCare &nbsp;<span style='opacity:.6;font-size:.85rem;font-weight:400'>"
    "Understand your bird's behavior · educational only, not a diagnosis or a substitute for an avian vet</span>",
    unsafe_allow_html=True,
)
c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
species = c1.selectbox("Species", list(SPECIES), format_func=SPECIES.get)
age = c2.selectbox("Age", AGE_STAGES)
climate = c3.selectbox("Weather", list(CLIMATES), format_func=CLIMATES.get)
c4.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
heat = c4.toggle("🌡️ Heat stress now", help="Very hot or humid, or cooling has failed (e.g. loadshedding).")

try:
    init_llm()
except LLMError as exc:
    st.error(f"{exc}")
    st.stop()
store, report = init_store()

clicked = None
for col, (label, text) in zip(st.columns(len(QUICK_PROMPTS)), QUICK_PROMPTS.items()):
    if col.button(label, use_container_width=True, key=f"chip-{label}"):
        clicked = text

# ---------------------------------------------------------------- answer area (latest only)
st.session_state.setdefault("history", [])
history: list[dict] = st.session_state.history
question = clicked or st.chat_input("Describe what your bird is doing…")
result = st.container()

if question:
    with result, st.spinner("Checking sources…"):
        urgent = detect_urgent(question)
        try:
            entry = {"q": question, **answer(question, species, age, climate, heat, [h["q"] for h in history])}
        except LLMError as exc:
            entry = {"q": question, "error": str(exc), "urgent": urgent}
    history.append(entry)

with result:
    if history:
        render_answer(history[-1])
    else:
        st.info("Tap a quick prompt above, or describe what your bird is doing in the box at the bottom.")

# ---------------------------------------------------------------- footer
if len(history) > 1:
    with st.expander(f"🕘 Earlier questions ({len(history) - 1})"):
        for h in reversed(history[:-1][-5:]):
            st.divider()
            render_answer(h)
with st.expander("ℹ️ About & knowledge base"):
    st.write(DISCLAIMER)
    st.caption(f"{store.count()} text chunks indexed from data/papers/")
    for w in report.warnings:
        st.warning(w)
    if st.button("Re-index data/papers"):
        with st.spinner("Re-indexing…"):
            rep = store.rebuild()
        st.success(f"Indexed {rep.chunks} chunks from {rep.files} files")
