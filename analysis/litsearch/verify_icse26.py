import json
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGETS = [
    "Runtime Evidence Acquisition Before Localization for LLM-Based Software Repair",
    "From Incident to Code: File-Level Localization of Production Incidents in Cloud Systems",
]


def openalex(title):
    url = (
        "https://api.openalex.org/works?filter=title.search:"
        + urllib.parse.quote(title)
        + "&per-page=5&mailto=research@example.com"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "lit-review/1.0"})
        data = json.load(urllib.request.urlopen(req, timeout=60))
        out = []
        for w in data.get("results", []):
            src = (w.get("primary_location") or {}).get("source") or {}
            out.append(
                {
                    "title": w.get("title"),
                    "year": w.get("publication_year"),
                    "venue": src.get("display_name"),
                    "doi": w.get("doi"),
                    "cited": w.get("cited_by_count"),
                    "url": (w.get("primary_location") or {}).get("landing_page_url"),
                    "type": w.get("type"),
                }
            )
        return out
    except Exception as exc:
        return [{"error": str(exc)}]


def crossref_title(title):
    url = (
        "https://api.crossref.org/works?query.title="
        + urllib.parse.quote(title)
        + "&rows=4&filter=from-pub-date:2025-01-01&mailto=research@example.com"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lit-review/1.0 (mailto:research@example.com)"})
            data = json.load(urllib.request.urlopen(req, timeout=60))
            out = []
            for it in data["message"]["items"]:
                out.append(
                    {
                        "title": " ".join(it.get("title") or []),
                        "venue": " | ".join(it.get("container-title") or []),
                        "doi": it.get("DOI"),
                        "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                    }
                )
            return out
        except Exception as exc:
            if attempt == 4:
                return [{"error": str(exc)}]
            time.sleep(10 * (attempt + 1))


for t in TARGETS:
    print("=" * 92)
    print("TARGET:", t)
    print("-- OPENALEX --")
    for r in openalex(t):
        print("  ", r)
    time.sleep(1)
    print("-- CROSSREF --")
    for r in crossref_title(t):
        print("  ", r)
    time.sleep(1)
