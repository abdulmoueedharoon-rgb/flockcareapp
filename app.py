"""FlockCare - thin Streamlit UI (chat, selectors, source drawer, disclaimers)."""
from __future__ import annotations

import streamlit as st

from config import AGE_STAGES, CLIMATES, SPECIES, load_settings
from llm.base import LLMError
from llm.factory import get_llm
from prompts.behavior_system import SYSTEM_PROMPT, build_user_prompt, detect_urgent
from rag.citations import LABEL_DISPLAY, assess_evidence, normalize_response, parse_response, source_cards
from rag.vector_store import VectorStore

st.set_page_config(page_title="FlockCare", page_icon="🦜", layout="centered")

DISCLAIMER = (
    "**FlockCare is educational, not a diagnosis.** It cannot replace a licensed avian veterinarian. "
    "Birds hide illness until they are very sick, so if you are worried, contact a vet today."
)
QUICK_PROMPTS = {
    "🪶 Fluffed up & quiet": "My bird is fluffed up, quiet and sleepy most of the day.",
    "🐦 Tail bobbing": "My bird's tail bobs up and down while it sits.",
    "🍽️ Head bobbing + regurgitation": "My bird bobs its head and then regurgitates food.",
    "✂️ Feather plucking": "My bird is plucking its own feathers.",
}
CARDS = (("likely_meaning", "🧭 Likely Meaning"), ("immediate_check", "🔎 Immediate Check"),
         ("what_to_do_today", "✅ What to Do Today"))


@st.cache_resource(show_spinner="Loading knowledge base (first run downloads a small embedding model)…")
def init_store():
    store = VectorStore(load_settings())
    return store, store.ensure_indexed()


@st.cache_resource
def init_llm():
    return get_llm(load_settings())


def items_md(items: list[dict]) -> str:
    lines = []
    for it in items:
        emoji, short = LABEL_DISPLAY[it["label"]]
        refs = " ".join(f"`S{n}`" for n in it["sources"])
        lines.append(f"- {emoji} *{short}*: {it['text']} {refs}".rstrip())
    return "\n".join(lines)


def render_reply(msg: dict) -> None:
    card, level = msg["card"], msg["level"]
    if msg["urgent"] or card["vet_urgency"] == "urgent":
        st.error("🚨 **Possible emergency.** Contact an avian-experienced vet now. Keep your bird quiet and minimally handled.")
    elif card["vet_urgency"] == "soon":
        st.warning("🩺 Please arrange a vet check within 24-48 hours.")
    if level == "research":
        st.success("Grounded in research papers from your corpus.")
    elif level == "general":
        st.info("Based on curated notes / lower-confidence passages. Treat as general guidance.")
    else:
        st.warning("No matching passages in your corpus, so nothing below is cited. This is general knowledge only.")
    for key, title in CARDS:
        if card[key]:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.markdown(items_md(card[key]))
    with st.container(border=True):
        st.markdown("#### 🚩 Red Flags (urgent avian vet)")
        st.markdown(items_md(card["red_flags"]))
    sources = msg["sources"]
    with st.expander(f"📚 Sources ({len(sources)})"):
        if not sources:
            st.write("No passages matched this question in `data/papers/`. Add relevant papers to improve grounding.")
        for s in sources:
            tag = "cited" if s["cited"] else "retrieved, not directly cited"
            st.markdown(f"**{s['citation']}**  \n{s['type']} · {s['by']} · match {s['score']} · _{tag}_")
            st.caption(s["snippet"])
    st.caption(f"Model provider: {msg['provider']}")


def answer(question: str, species: str, age: str, climate: str, heat: bool, earlier: list[str]) -> dict:
    settings, (store, _) = load_settings(), init_store()
    llm = init_llm()
    hits = store.search(f"{SPECIES[species]} {question}" + (" heat stress" if heat else ""), species=species)
    level, relevant = assess_evidence(hits, settings)
    urgent = detect_urgent(question)
    prompt = build_user_prompt(question, species, age, climate, heat, relevant, level, earlier)
    raw = llm.generate(SYSTEM_PROMPT, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=2000)
    data = parse_response(raw) or {"likely_meaning": [{"text": raw[:1500], "label": "uncertain"}]}
    card = normalize_response(data, relevant, level, force_urgent=urgent)
    return {"card": card, "sources": source_cards(relevant, card["cited"]), "level": level,
            "provider": llm.last_provider, "urgent": urgent}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🦜 Your bird")
    species = st.selectbox("Species", list(SPECIES), format_func=SPECIES.get)
    age = st.selectbox("Age stage", AGE_STAGES)
    climate = st.selectbox("Season / climate", list(CLIMATES), format_func=CLIMATES.get)
    heat = st.toggle("🌡️ Heat-stress conditions right now", help="Very hot, humid, or cooling has failed (e.g. loadshedding).")
    st.divider()
    store, report = init_store()
    st.caption(f"Knowledge base: {store.count()} chunks indexed")
    for w in report.warnings:
        st.warning(w)
    if st.button("Re-index data/papers"):
        with st.spinner("Re-indexing…"):
            rep = store.rebuild()
        st.success(f"Indexed {rep.chunks} chunks from {rep.files} files")
    st.divider()
    st.markdown(DISCLAIMER)

# ---------------------------------------------------------------- main
st.title("🦜 FlockCare")
st.caption("Understand your bird's behavior, grounded in sources, tuned for Pakistan's climate.")
st.warning(DISCLAIMER, icon="⚕️")

try:
    init_llm()
except LLMError as exc:
    st.error(f"{exc}\n\nCopy `.env.example` to `.env`, add a free API key, and restart.")
    st.stop()

st.session_state.setdefault("messages", [])
clicked = None
for col, (label, text) in zip(st.columns(len(QUICK_PROMPTS)), QUICK_PROMPTS.items()):
    if col.button(label, use_container_width=True, key=f"chip-{label}"):
        clicked = text

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🦜" if m["role"] == "assistant" else None):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_reply(m)

question = clicked or st.chat_input("Describe what your bird is doing…")
if question:
    earlier = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🦜"):
        try:
            with st.spinner("Checking sources…"):
                reply = answer(question, species, age, climate, heat, earlier)
            reply["role"] = "assistant"
            render_reply(reply)
            st.session_state.messages.append(reply)
        except LLMError as exc:
            st.error(f"All LLM providers failed. {exc}")
            if detect_urgent(question):
                st.error("🚨 Your description sounds urgent. Please contact an avian vet now.")
