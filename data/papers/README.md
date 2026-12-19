# data/papers

Everything here is indexed by FlockCare (`.pdf`, `.txt`, `.md`; this README is ignored).

## What is included
- **13 curated care notes** (`01_*.txt` to `13_*.txt`): original general guidance written for this MVP (behavior, diet, sleep, droppings, hazards, first aid, species profiles, molting, Pakistani climate). They are labeled `curated_note`, so answers from them show as "General avian knowledge". They are not peer-reviewed.
- **`papers_manifest.json`**: 8 verified open-access / repository research papers with correct title, authors, year, and links.
- **`fetch_papers.py`**: downloads the PDFs and writes `.meta.json` sidecars so citations are accurate.

## Getting the research papers
```bash
python data/papers/fetch_papers.py
```
Entries marked `MANUAL` have no direct PDF link; open the `page_url` in the manifest, download the PDF, and save it under the listed file name. Scanned PDFs without a text layer need OCR first.

## Copyright and GitHub
- Only the CC BY papers (Vetere 2020, Pessato 2020, and the Frontiers 2025 review, which should be CC) are clearly safe to commit to a public repo.
- The others are repository or accepted-manuscript copies. Keep them out of a public repo (a private repo or local only), or add `data/papers/*.pdf` back into `.gitignore` for those files.
- Streamlit Cloud reads the PDFs from the repo you connect, so a private repo works if you want all of them online.

## Adding your own
Add PDFs plus an optional `same_name.meta.json`:
```json
{"title": "Paper title", "authors": "Surname A, Surname B", "year": 2019,
 "species": "budgie, cockatiel", "source_type": "research"}
```
`species` keys: `budgie, cockatiel, lovebird, ringneck, finch, java_sparrow`, or `all`. Then click **Re-index data/papers** in the sidebar.
