import json
import re
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TITLES = [
    "Runtime Evidence Acquisition Before Localization for LLM-Based Software Repair",
    "From Incident to Code File-Level Localization of Production Incidents in Cloud Systems",
    "Issue Localization via LLM-Driven Iterative Code Graph Searching",
    "Characterizing Multi-Hunk Patches Divergence Proximity and LLM Repair Challenges",
    "LLM-BL Large Language Models are Zero-Shot Rankers for Bug Localization",
]


def crossref(title):
    url = (
        "https://api.crossref.org/works?query.bibliographic="
        + urllib.parse.quote(title)
        + "&rows=3&filter=from-pub-date:2024-01-01&mailto=research@example.com"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "lit-review/1.0 (mailto:research@example.com)"}
            )
            data = json.load(urllib.request.urlopen(req, timeout=60))
            break
        except Exception as exc:
            if attempt == 4:
                return [{"error": str(exc)}]
            import time

            time.sleep(6 * (attempt + 1))
    try:
        out = []
        for it in data["message"]["items"]:
            out.append(
                {
                    "title": " ".join(it.get("title") or []),
                    "venue": " | ".join(it.get("container-title") or []),
                    "doi": it.get("DOI"),
                    "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                    "cites": it.get("is-referenced-by-count"),
                    "authors": [a.get("family") for a in (it.get("author") or [])][:5],
                }
            )
        return out
    except Exception as exc:
        return [{"error": str(exc)}]


def arxiv(title):
    key = " ".join(w for w in title.split() if w.lower() not in ("for", "the", "a", "an", "and", "via", "using"))
    url = (
        "http://export.arxiv.org/api/query?search_query="
        + urllib.parse.quote(f'all:"{key}"')
        + "&max_results=4"
    )
    x = ""
    for attempt in range(4):
        try:
            x = urllib.request.urlopen(url, timeout=90).read().decode("utf-8", "replace")
            break
        except Exception as exc:
            if attempt == 3:
                return [{"error": str(exc)}]
            import time

            time.sleep(8 * (attempt + 1))
    try:
        titles = re.findall(r"<title>(.*?)</title>", x, re.S)
        ids = re.findall(r"<id>(http://arxiv.org/abs/.*?)</id>", x)
        sums = re.findall(r"<summary>(.*?)</summary>", x, re.S)
        out = []
        for t, i, s in zip(titles[1:], ids, sums[1:]):
            out.append({"title": " ".join(t.split()), "url": i, "abstract": " ".join(s.split())[:1100]})
        return out
    except Exception as exc:
        return [{"error": str(exc)}]


for t in TITLES:
    print("=" * 96)
    print("TARGET:", t)
    print("-- CROSSREF --")
    for r in crossref(t):
        if "error" in r:
            print("   ERROR:", r["error"])
        else:
            print(f"   {r['title'][:88]}")
            print(f"      {r['venue'][:80]} | {r['year']} | cites={r['cites']} | {r['doi']}")
            print(f"      authors={', '.join(x or '?' for x in r['authors'])}")
    print("-- ARXIV --")
    for r in arxiv(t):
        if "error" in r:
            print("   ERROR:", r["error"])
        else:
            print(f"   {r['title'][:88]}")
            print(f"      {r['url']}")
            print(f"      {r.get('abstract','')[:700]}")
