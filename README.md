# 🦜 FlockCare

A Streamlit + Python RAG app that helps pet bird owners in Pakistan interpret bird behavior (budgies, cockatiels, lovebirds, Indian ring-necked parakeets, finches, Java sparrows).

> **Not a vet.** FlockCare is educational and non-diagnostic. It cannot replace a licensed avian veterinarian.

## Features
- Species / age / season selectors and a heat-stress toggle (summer heat, monsoon humidity, winter drafts, gas-heater and smog hazards).
- Quick-prompt chips and structured cards: **Likely Meaning, Immediate Check, What to Do Today, Red Flags, Sources**.
- Strict grounding: each item is labeled 🔬 Research-backed, 📘 General avian knowledge or ⚠️ Uncertain / needs vet. Labels and citations are *verified in code* against retrieved chunks, so invalid citations are dropped and "research" is downgraded unless a research-type source is actually cited.
- Transparent "no match" handling: if the corpus has nothing relevant, the UI says so and shows no citations.
- Keyword emergency screen (open-beak breathing, blood, fumes, etc.) that works even if every LLM fails.

## Project layout
```
app.py              thin Streamlit UI
config.py           env/secrets, provider order, paths, defaults
llm/                base interface, factory, Groq client
rag/                ingest.py, vector_store.py (Chroma), citations.py
prompts/            behavior_system.py (system prompt, prompt builder, emergency screen)
data/papers/        your PDFs + sample curated notes (see its README)
```

## Setup (Python 3.11+)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add at least one API key
streamlit run app.py
```
First run downloads Chroma's small local embedding model (~80 MB) and indexes `data/papers/`.

## LLM setup (Groq, free tier)
Create a key at https://console.groq.com/keys and set `GROQ_API_KEY` (and optionally `GROQ_MODEL`) in `.env`, or in Streamlit Secrets when deployed. Groq retires models from time to time, so update `GROQ_MODEL` if you see "model not found". To add another provider, create a client in `llm/` and return it from `llm/factory.py`.

## Adding research papers
Drop open-access PDFs into `data/papers/` (optional `name.meta.json` for title/authors/year/species) and click **Re-index** in the sidebar. Details: `data/papers/README.md`.

## GitHub upload notes
- `.env`, `data/chroma/` and `.streamlit/secrets.toml` are git-ignored. Never commit keys.
- Only commit PDFs you have redistribution rights for (many are open access, but check each license); otherwise keep them local.
- Deploy on Streamlit Community Cloud: connect the repo, set the keys under *Secrets* (same names as `.env.example`). The index rebuilds on each cold start since its disk is ephemeral.

## Limitations
- The sample notes are curated general guidance, not peer-reviewed research. Until you add real papers, nothing will be labeled "Research-backed".
- Retrieval uses a general-purpose English embedding model; species tagging relies on your metadata.
- LLMs can still err in wording. The app constrains labels and citations, but not the correctness of every sentence.
- No images or audio, no diagnosis, no medication advice. Avian vets can be hard to reach in some areas, so call ahead.
- Groq's free tier is rate-limited; if you hit limits, wait a minute and retry.
