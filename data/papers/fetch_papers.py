"""Download the open-access papers listed in papers_manifest.json.

Run from anywhere:  python data/papers/fetch_papers.py
Writes <file>.pdf and <file>.meta.json next to this script (the app reads both).
Entries with pdf_url = null must be downloaded manually from page_url and saved
under the listed file name; their .meta.json is still created here.
Only the Python standard library is used.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    for item in json.loads((HERE / "papers_manifest.json").read_text(encoding="utf-8")):
        pdf = HERE / item["file"]
        meta = {k: item[k] for k in ("title", "authors", "year", "species", "source_type")}
        pdf.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if pdf.exists():
            print(f"have     {pdf.name}")
        elif not item.get("pdf_url"):
            print(f"MANUAL   {pdf.name}  <- {item['page_url']}")
        else:
            try:
                req = urllib.request.Request(item["pdf_url"], headers={"User-Agent": "Mozilla/5.0 FlockCare"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if not data.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                pdf.write_bytes(data)
                print(f"saved    {pdf.name} ({len(data) // 1024} KB)")
            except Exception as exc:
                print(f"FAILED   {pdf.name}: {exc}  -> download manually from {item['page_url']}")


if __name__ == "__main__":
    main()
