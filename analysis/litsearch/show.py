import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
c = json.load(open(HERE + "/corpus.json", encoding="utf-8"))

PAT = sys.argv[1]
SHOW_ABS = "--abs" in sys.argv
rx = re.compile(PAT, re.I)

matches = [r for r in c if rx.search(r["title"] + " " + (r.get("abstract") or ""))]
matches.sort(key=lambda r: (-(r["citation_count"] or 0), r.get("year") or 0))
print(f"MATCHES: {len(matches)}")
for i, r in enumerate(matches, 1):
    print("=" * 100)
    print(f"[{i}] {r.get('year')} | cites={r['citation_count']} | {r['source_str']} | batches={','.join(r['batches'])}")
    print(f"TITLE: {r['title']}")
    print(f"VENUE: {r['venue']}")
    print(f"AUTHORS: {', '.join((r.get('authors') or [])[:6])}")
    if r.get("doi"):
        print(f"DOI: {r['doi']}")
    if r.get("url"):
        print(f"URL: {r['url']}")
    if SHOW_ABS and r.get("abstract"):
        print(f"ABSTRACT: {r['abstract'][:1800]}")
