"""FlockCare - thin Streamlit UI (chat, species/age selectors, source drawer, disclaimers)."""
from __future__ import annotations

import streamlit as st

from config import AGE_STAGES, CLIMATES, SPECIES, load_settings
from llm.base import LLMError
from llm.factory import get_llm
from prompts.behavior_system import SYSTEM_PROMPT, build_user_prompt, detect_urgent
from rag.citations import assess_evidence, normalize_response, parse_response, source_cards
from rag.vector_store import VectorStore

st.set_page_config(page_title="FlockCare", page_icon="🦜", layout="centered", initial_sidebar_state="collapsed")
st.markdown("<style>.block-container{padding-top:2rem;max-width:760px}</style>", unsafe_allow_html=True)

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
CARDS = (("likely_meaning", "🧭 Likely Meaning"), ("immediate_check", "🔎 Immediate Check"),
         ("what_to_do_today", "✅ What to Do Today"))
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


def render_reply(msg: dict) -> None:
    card, level = msg["card"], msg["level"]
    if msg["urgent"] or card["vet_urgency"] == "urgent":
        st.error("🚨 **Possible emergency.** Contact an avian-experienced vet now. Keep your bird quiet and handle it as little as possible.")
    elif card["vet_urgency"] == "soon":
        st.warning("🩺 See a vet within 24-48 hours.")
    for key, title in CARDS:
        if card[key]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.markdown(items_md(card[key]))
    st.error("**🚩 Red Flags (see an avian vet urgently)**\n\n" + items_md(card["red_flags"]))

    used = [i for sec in ("likely_meaning", "immediate_check", "what_to_do_today", "red_flags") for i in card[sec]]
    legend = []
    if any(i["label"] == "research" for i in used):
        legend.append("🔬 research-backed")
    if any(i["label"] == "uncertain" for i in used):
        legend.append("⚠️ uncertain / needs vet")
    note = "No matching sources found, so this is general knowledge only." if level == "none" else "General guidance from curated notes and papers."
    st.caption(" · ".join([note, *legend]))

    sources = msg["sources"]
    if sources:
        with st.expander(f"📚 Sources ({len(sources)})"):
            for s in sources:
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
st.title("🦜 FlockCare")
st.caption("⚕️ " + DISCLAIMER.split(". ")[0] + ". Not a substitute for an avian vet.")

c1, c2, c3 = st.columns(3)
species = c1.selectbox("Species", list(SPECIES), format_func=SPECIES.get)
age = c2.selectbox("Age", AGE_STAGES)
climate = c3.selectbox("Weather", list(CLIMATES), format_func=CLIMATES.get)
heat = st.toggle("🌡️ Heat-stress right now (very hot, humid, or cooling has failed)")

try:
    init_llm()
except LLMError as exc:
    st.error(f"{exc}")
    st.stop()
store, report = init_store()

# ---------------------------------------------------------------- chat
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
            st.error(f"The AI service didn't respond. {exc}")
            if detect_urgent(question):
                st.error("🚨 Your description sounds urgent. Please contact an avian vet now.")

# ---------------------------------------------------------------- footer
with st.expander("ℹ️ About & knowledge base"):
    st.write(DISCLAIMER)
    st.caption(f"{store.count()} text chunks indexed from data/papers/")
    for w in report.warnings:
        st.warning(w)
    if st.button("Re-index data/papers"):
        with st.spinner("Re-indexing…"):
            rep = store.rebuild()
        st.success(f"Indexed {rep.chunks} chunks from {rep.files} files")
