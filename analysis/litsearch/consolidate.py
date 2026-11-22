"""Merge all raw search batches into one deduped, ranked corpus."""

import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

records = {}
source_counts = defaultdict(int)

for path in sorted(glob.glob(os.path.join(HERE, "*.json"))):
    name = os.path.basename(path)
    if name.startswith("batch") or name in ("all.json", "corpus.json"):
        continue
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(data, dict):
        continue
    for src, papers in data.items():
        if not isinstance(papers, list):
            continue
        for p in papers:
            title = (p.get("title") or "").strip()
            if not title:
                continue
            source_counts[src] += 1
            key = p.get("doi") or p.get("arxiv_id") or title.lower().strip()
            if key not in records:
                records[key] = {
                    "title": title,
                    "year": p.get("year"),
                    "venue": (p.get("venue") or "").strip(),
                    "abstract": (p.get("abstract") or "").strip(),
                    "authors": p.get("authors") or [],
                    "citation_count": p.get("citation_count") or 0,
                    "url": p.get("url") or "",
                    "doi": p.get("doi"),
                    "arxiv_id": p.get("arxiv_id"),
                    "publication_date": p.get("publication_date"),
                    "sources": [],
                    "batches": [],
                }
            rec = records[key]
            rec["sources"].append(src)
            rec["batches"].append(name.replace(".json", ""))
            if (p.get("abstract") or "").strip() and not rec["abstract"]:
                rec["abstract"] = p["abstract"].strip()
            if not rec["url"] and p.get("url"):
                rec["url"] = p["url"]
            if not rec["doi"] and p.get("doi"):
                rec["doi"] = p["doi"]
            rec["citation_count"] = max(rec["citation_count"] or 0, p.get("citation_count") or 0)
            if len(p.get("venue") or "") > len(rec["venue"]):
                rec["venue"] = (p.get("venue") or "").strip()


def venue_key(v):
    return re.sub(r"[^a-z0-9]+", " ", (v or "").lower()).strip()


norm = {}
for key, rec in list(records.items()):
    t = re.sub(r"[^a-z0-9]+", " ", rec["title"].lower()).strip()
    if t in norm:
        other = records[norm[t]]
        other["sources"] = sorted(set(other["sources"]) | set(rec["sources"]))
        other["batches"] = sorted(set(other["batches"]) | set(rec["batches"]))
        other["citation_count"] = max(other["citation_count"], rec["citation_count"])
        if not other["abstract"] and rec["abstract"]:
            other["abstract"] = rec["abstract"]
        if not other["url"] and rec["url"]:
            other["url"] = rec["url"]
        if not other["doi"] and rec["doi"]:
            other["doi"] = rec["doi"]
        del records[key]
    else:
        norm[t] = key

corpus = list(records.values())

SE_VENUE_PAT = re.compile(
    r"icse|fse|ase|msr|saner|icsme|ecse|emos|"
    r"conference on software engineering|"
    r"acm sigsoft|esm|journal of systems and software|information and software technolog|"
    r"transactions on software engineering|empirical software engineering|"
    r"annual conference",
    re.I,
)

for rec in corpus:
    rec["is_se_venue"] = bool(SE_VENUE_PAT.search(venue_key(rec["venue"])))
    rec["source_str"] = ",".join(sorted(set(rec["sources"])))

corpus.sort(key=lambda r: (-(r["citation_count"] or 0), r.get("year") or 0))

with open(os.path.join(HERE, "corpus.json"), "w", encoding="utf-8") as fh:
    json.dump(corpus, fh, ensure_ascii=False, indent=1)

print(f"per-source raw hits: {dict(source_counts)}")
print(f"unique records: {len(corpus)}")
print(f"with abstract: {sum(1 for r in corpus if r['abstract'])}")
print(f"SE-venue-looking: {sum(1 for r in corpus if r['is_se_venue'])}")
print(f"sources present: {sorted(set(s for r in corpus for s in r['sources']))}")
