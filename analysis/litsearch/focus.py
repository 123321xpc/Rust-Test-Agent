import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
c = json.load(open(HERE + "/corpus.json", encoding="utf-8"))

MODE = sys.argv[1] if len(sys.argv) > 1 else "focus"


def blob(r):
    return r["title"] + " " + (r.get("abstract") or "")


TOPIC = r"cross-file|cross file|multi-file|multi file|localiz|repair|fixing|defect|bug|fault"
METHOD = (
    r"LLM|large language|agent|graph|retriev|knowledge graph|dependenc|impact|"
    r"call graph|stack|trail|chain of thought|self-evol|self-revise|refine"
)

if MODE == "focus":
    sel = [r for r in c if re.search(TOPIC, blob(r), re.I) and re.search(METHOD, blob(r), re.I)]
    sel.sort(key=lambda r: (-(r["citation_count"] or 0), r.get("year") or 0))
    print("FOCUS COUNT", len(sel))
    for r in sel[:80]:
        print(
            f"{r.get('year')} | {r['citation_count']:>5} | {r['title'][:92]} | "
            f"{r['venue'][:36]} | {r['source_str']}"
        )
elif MODE == "rust":
    sel = [r for r in c if re.search(r"\bRust\b", blob(r), re.I)]
    sel.sort(key=lambda r: (-(r["citation_count"] or 0), r.get("year") or 0))
    print("RUST COUNT", len(sel))
    for r in sel:
        print(
            f"{r.get('year')} | {r['citation_count']:>5} | {r['title'][:92]} | "
            f"{r['venue'][:36]} | {r['source_str']}"
        )
elif MODE == "se":
    sel = [r for r in c if r["is_se_venue"] and re.search(TOPIC, blob(r), re.I)]
    sel.sort(key=lambda r: (-(r["citation_count"] or 0), r.get("year") or 0))
    print("SE-VENUE COUNT", len(sel))
    for r in sel[:80]:
        print(
            f"{r.get('year')} | {r['citation_count']:>5} | {r['title'][:92]} | "
            f"{r['venue'][:36]} | {r['source_str']}"
        )
