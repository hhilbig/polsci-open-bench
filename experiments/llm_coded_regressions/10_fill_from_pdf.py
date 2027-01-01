"""Fill 1991-2019 gaps from single-document PDFs. The site has no web text for the 2009 to 2016 books, only PDFs.
Usage: 10_fill_from_pdf.py speeches_match.csv docs.jsonl PDF_DIR OUT.jsonl   (match = output of 06, with gaps)
Picks for each unmatched speech the listed document with the same date (one day apart at most) and at least 75%
of the title words, downloads its PDF (one per second) and writes it in the format of docs.jsonl."""
import sys, json, re, subprocess, time, urllib.request
from pathlib import Path
import pandas as pd
STOP = set("the a an of and in on at to for with by from s his".split())
MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
def cut(t, title):
    """The PDFs hold whole pages, so keep the part from this document's own title and date to its note."""
    a = toks(title); best = (0, None)
    for m in re.finditer(rf"(?:{MONTH}) \d{{1,2}}, 20\d\d\s*\n", t):
        b = toks(t[max(0, m.start() - len(title) - 60): m.start()]); c = len(a & b) / max(1, len(a))
        if c > best[0]: best = (c, m.end())
    if best[1] is None or best[0] < .7: return None
    t = t[best[1]:]; n = re.search(r"\n\W?NOTE: ", t)
    t = t[:n.start()] if n else t
    t = re.sub(r"(?m)^(.{0,14}\/ )?Administration of Barack Obama, 20\d\d( \/ .{0,10})?$|^\d{1,4}$|^\f", "", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def toks(s):
    s = re.sub(r"['’`]s\b", "s", s.lower()); s = re.sub(r"(?<=\w)['’`.](?=\w)", "", s)
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP}
mf, docs, pdir, out = sys.argv[1:]
m = pd.read_csv(mf); m = m[m.doc_id.isna()]; m["date"] = pd.to_datetime(m.date)
Path(pdir).mkdir(parents=True, exist_ok=True)
E = [d for d in map(json.loads, open(docs)) if "Page Not Found" in (d["text"] or "")[:3000] and d["date"]]
pairs = []
for i, r in enumerate(m.itertuples()):
    a = toks(r.slug.replace("-", " "))
    for j, d in enumerate(E):
        off = abs((pd.Timestamp(d["date"]) - r.date).days)
        if off <= 1 and a:
            b = toks(d["title"]); c = len(a & b) / len(a)
            if c >= .75: pairs.append((c, len(a & b) / len(a | b), -off, i, j))
ui, uj = set(), set()
with open(out, "w") as f:
    for c, _, _, i, j in sorted(pairs, reverse=True):
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); d = E[j]; p = Path(pdir) / f"{d['id']}.pdf"
        if not p.exists():
            time.sleep(1)
            q = urllib.request.Request(f"https://www.govinfo.gov/content/pkg/{d['package']}/pdf/{d['id']}.pdf", headers={"User-Agent": "research-fetch"})
            try: b = urllib.request.urlopen(q, timeout=60).read()
            except OSError as e: print("failed", d["id"], e); continue
            if b[:4] != b"%PDF": print("no pdf", d["id"]); continue
            p.write_bytes(b)
        d["text"] = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True).stdout
        d["text"] = cut(d["text"], d["title"])
        if not d["text"]: print("title not found in", d["id"], d["title"]); continue
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(len(ui), "documents requested")
