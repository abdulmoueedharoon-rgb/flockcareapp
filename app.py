"""FlockCare - thin Streamlit UI: fixed selectors on top, scrollable chat box, input pinned at the bottom."""
from __future__ import annotations

import streamlit as st

from config import AGE_STAGES, CLIMATES, SPECIES, load_settings
from llm.base import LLMError
from llm.factory import get_llm
from prompts.behavior_system import SYSTEM_PROMPT, build_user_prompt, detect_urgent
from rag.citations import assess_evidence, normalize_response, parse_response, source_cards
from rag.vector_store import VectorStore

CHAT_HEIGHT = 340  # pixels of the scrollable chat box; raise or lower to fit your screen

st.set_page_config(page_title="FlockCare", page_icon="🦜", layout="centered", initial_sidebar_state="collapsed")
st.markdown("<style>.block-container{padding-top:3.8rem;padding-bottom:2rem;max-width:820px}</style>", unsafe_allow_html=True)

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


def render_reply(h: dict) -> None:
    card, level = h["card"], h["level"]
    if h["urgent"] or card["vet_urgency"] == "urgent":
        st.error("🚨 **Possible emergency.** Contact an avian-experienced vet now. Keep your bird quiet and handle it as little as possible.")
    elif card["vet_urgency"] == "soon":
        st.warning("🩺 See a vet within 24-48 hours.")
    for key, title in CARDS:
        if card[key]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.markdown(items_md(card[key]))
    flags_md = items_md(card["red_flags"])
    if h["urgent"] or card["vet_urgency"] in ("urgent", "soon"):
        st.error("**🚩 Red Flags (see an avian vet urgently)**\n\n" + flags_md)
    else:  # routine question: keep the warning signs tucked away instead of always on screen
        with st.expander("🚩 Warning signs to watch for"):
            st.markdown(flags_md)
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


def render_assistant(h: dict) -> None:
    if h.get("error"):
        if h["urgent"]:
            st.error("🚨 Your description sounds urgent. Please contact an avian vet now.")
        st.error(f"The AI service didn't respond. {h['error']}")
    else:
        render_reply(h)


def render_entry(h: dict) -> None:
    with st.chat_message("user"):
        st.markdown(h["q"])
    with st.chat_message("assistant", avatar="🦜"):
        render_assistant(h)


def scroll_chat_to_bottom(nonce: int) -> None:
    """Keep the chat box scrolled to the newest message (scroll up for older ones)."""
    html = f"""<script>/* {nonce} */
        const d = window.parent.document;
        function go() {{
          const root = d.querySelector('.st-key-chatbox');
          if (!root) return;
          let els = [root, ...root.querySelectorAll('*')];
          let up = root.parentElement;
          for (let i = 0; i < 3 && up; i++, up = up.parentElement) els.push(up);
          for (const el of els) {{
            const o = getComputedStyle(el).overflowY;
            if ((o === 'auto' || o === 'scroll') && el.scrollHeight > el.clientHeight) el.scrollTop = el.scrollHeight;
          }}
        }}
        [50, 250, 700].forEach(t => setTimeout(go, t));
        </script>"""
    if hasattr(st, "iframe"):  # newer Streamlit
        st.iframe(html, height=1)
    else:  # older Streamlit
        import streamlit.components.v1 as components

        components.html(html, height=0)


def answer(question: str, species: str, age: str, climate: str, heat: bool, earlier: list[str]) -> dict:
    settings, (store, _) = load_settings(), init_store()
    llm = init_llm()
    prev = earlier[-1].split(" -> ")[0] if earlier else ""
    query = question if (len(question.split()) >= 8 or not prev) else f"{prev} {question}"  # short follow-up: keep the topic
    hits = store.search(query + (" heat stress" if heat else ""), species=species)
    level, relevant = assess_evidence(hits, settings)
    urgent = detect_urgent(question)
    prompt = build_user_prompt(question, species, age, climate, heat, relevant, level, earlier)
    msgs = [{"role": "user", "content": prompt}]
    raw = llm.generate(SYSTEM_PROMPT, msgs, temperature=0.2, max_tokens=1800, json_mode=True)
    data = parse_response(raw)
    if data is None:  # one retry asking for clean JSON
        msgs += [{"role": "assistant", "content": raw[:1500]},
                 {"role": "user", "content": "That was not valid JSON. Reply again with ONLY the JSON object."}]
        data = parse_response(llm.generate(SYSTEM_PROMPT, msgs, temperature=0.1, max_tokens=1800, json_mode=True))
    if data is None:
        data = {"likely_meaning": [{"text": "I couldn't format a full answer this time. Please try again or rephrase.", "label": "uncertain"}]}
    card = normalize_response(data, relevant, level, force_urgent=urgent)
    return {"card": card, "sources": source_cards(relevant, card["cited"]), "level": level, "urgent": urgent}


def history_context(history: list[dict]) -> list[str]:
    """Last few exchanges (question + the main point of the answer) so follow-up questions make sense."""
    out = []
    for h in history[-3:]:
        card = h.get("card")
        main = card["likely_meaning"][0]["text"] if card and card["likely_meaning"] else ""
        out.append(f"{h['q']} -> you said: {main}" if main else h["q"])
    return out


def new_chat() -> None:
    """Clear the conversation and put the selectors back to their defaults."""
    st.session_state.history = []
    st.session_state.species = list(SPECIES)[0]
    st.session_state.age = AGE_STAGES[0]
    st.session_state.climate = list(CLIMATES)[0]
    st.session_state.heat = False


# ---------------------------------------------------------------- fixed top: title + selectors + chips
st.markdown(
    "#### 🦜 FlockCare &nbsp;<span style='opacity:.6;font-size:.85rem;font-weight:400'>"
    "educational only, not a diagnosis or a substitute for an avian vet</span>",
    unsafe_allow_html=True,
)
c1, c2, c3 = st.columns(3)
species = c1.selectbox("Species", list(SPECIES), format_func=SPECIES.get, key="species")
age = c2.selectbox("Age", AGE_STAGES, key="age")
climate = c3.selectbox("Weather", list(CLIMATES), format_func=CLIMATES.get, key="climate")

t1, t2, t3 = st.columns([4, 1.4, 1.2])
heat = t1.toggle("🌡️ Heat stress now (very hot, humid, or cooling has failed)", key="heat")
t2.button("🧹 New chat", on_click=new_chat, use_container_width=True)

try:
    init_llm()
except LLMError as exc:
    st.error(f"{exc}")
    st.stop()
store, report = init_store()

with t3.popover("ℹ️ About", use_container_width=True):
    st.write(DISCLAIMER)
    st.caption(f"{store.count()} text chunks indexed from data/papers/")
    for w in report.warnings:
        st.warning(w)
    if st.button("Re-index data/papers"):
        with st.spinner("Re-indexing…"):
            rep = store.rebuild()
        st.success(f"Indexed {rep.chunks} chunks from {rep.files} files")

clicked = None
for col, (label, text) in zip(st.columns(len(QUICK_PROMPTS)), QUICK_PROMPTS.items()):
    if col.button(label, use_container_width=True, key=f"chip-{label}"):
        clicked = text

# ---------------------------------------------------------------- scrollable chat (newest at the bottom) + input below it
st.session_state.setdefault("history", [])
history: list[dict] = st.session_state.history
chat = st.container(height=CHAT_HEIGHT, border=True, key="chatbox")
input_slot = st.container()  # the input sits right under the chat box, so it is always on screen
with input_slot:
    typed = st.chat_input("Describe what your bird is doing…")
question = clicked or typed

with chat:
    for h in history:  # oldest first, newest at the bottom
        render_entry(h)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🦜"):
            with st.spinner("Checking sources…"):
                urgent = detect_urgent(question)
                try:
                    entry = {"q": question, **answer(question, species, age, climate, heat, history_context(history))}
                except LLMError as exc:
                    entry = {"q": question, "error": str(exc), "urgent": urgent}
            render_assistant(entry)
        history.append(entry)
    elif not history:
        st.info("Tap a quick prompt above, or describe what your bird is doing in the box below.")

scroll_chat_to_bottom(len(history))
