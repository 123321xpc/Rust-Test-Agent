"""Run paper_search across query batches and dump raw JSON (with abstracts)."""

import json
import os
import sys

SKILL_SCRIPTS = r"C:\Users\vickey\.codex\skills\paper_search\scripts"
sys.path.insert(0, SKILL_SCRIPTS)

from search_papers import search_papers  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
    with open(sys.argv[1], encoding="utf-8") as fh:
        BATCHES = json.load(fh)
else:
    BATCHES = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}

ALL = ["semantic_scholar", "open_alex", "arxiv", "openreview", "crossref", "dblp"]

for name, spec in BATCHES.items():
    queries = spec["queries"]
    start_year = spec.get("start_year", 2018)
    end_year = spec.get("end_year", 2026)
    max_results = spec.get("max_papers", 12)
    sources = spec.get("sources", ALL)
    print(f"=== BATCH {name}: {queries} ({start_year}-{end_year}) ===", flush=True)
    res = search_papers(
        query=queries,
        start_year=start_year,
        end_year=end_year,
        max_results=max_results,
        sources=sources,
        parallel=True,
    )
    counts = {k: len(v) for k, v in res.items()}
    print(f"    hits: {counts}", flush=True)
    out_path = os.path.join(OUT_DIR, f"{name}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"    -> {out_path}", flush=True)

print("ALL DONE", flush=True)
