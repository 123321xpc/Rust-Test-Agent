import json
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOIS = [
    "10.1145/3770581",
    "10.1145/3831051",
    "10.1145/3832783.3834350",
    "10.1109/ICPC66645.2025.00064",
    "10.1109/ASE63991.2025.00249",
    "10.1109/ASE63991.2025.00137",
    "10.1109/SANER64311.2025.00094",
    "10.1109/ICSME67971.2026.00121",
    "10.1109/SANER67736.2026.00107",
]


def crossref_doi(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi) + "?mailto=research@example.com"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lit-review/1.0 (mailto:research@example.com)"})
            it = json.load(urllib.request.urlopen(req, timeout=60))["message"]
            return {
                "title": " ".join(it.get("title") or []),
                "venue": " | ".join(it.get("container-title") or []),
                "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "cites": it.get("is-referenced-by-count"),
                "authors": [a.get("family") for a in (it.get("author") or [])][:8],
                "abstract": " ".join((it.get("abstract") or "").split())[:1500],
                "url": it.get("URL"),
            }
        except Exception as exc:
            if attempt == 4:
                return {"error": str(exc)}
            time.sleep(10 * (attempt + 1))


for doi in DOIS:
    r = crossref_doi(doi)
    print("=" * 92)
    print("DOI:", doi)
    if "error" in r:
        print("   ERROR:", r["error"])
        continue
    print(f"   TITLE : {r['title']}")
    print(f"   VENUE : {r['venue']}")
    print(f"   YEAR  : {r['year']}   CITES(Crossref): {r['cites']}")
    print(f"   AUTH  : {', '.join(a or '?' for a in r['authors'])}")
    if r["abstract"]:
        print(f"   ABS   : {r['abstract'][:1100]}")
    time.sleep(1.5)
