"""Combine the matched speeches of all years into one file with the speech text only.
Usage: 09_build_speech_texts.py speeches.xlsx recent_match.csv scan.jsonl OUT.jsonl docs.jsonl [more.jsonl]
Removes from the 1991-2019 texts the file header, title and date, page marks, and the editors' note with its
subject index at the end. The scanned years are already cleaned by 07_match_scanned_speeches.py.
Output fields: link, date, president, score, slug, source, doc, share, n_words, text."""
import sys, json, re
import pandas as pd

MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"

def clean(t):
    if not re.search(rf"^(\[(Public|Weekly|Daily)|Administration of|\s*<?DOC>?)", t): return t     # already cut by 10_fill_from_pdf.py
    head = t[:1500]
    d = [m for m in re.finditer(rf"(?:{MONTH}) \d{{1,2}}, \d{{4}}(?!\])", head)]
    if t.startswith("[Public Papers") or t.startswith("[Weekly") or t.startswith("[Daily"):
        d = [m for m in d if re.match(r"\s*\n", head[m.end():] + "\n") and re.search(r"\n[ \t]*$", head[:m.start()])]
    if d: t = t[d[0].end():]
    n = [m.start() for m in re.finditer(r"(?:^|\s)(?:NOTE|Note): ", t)]
    n = [i for i in n if len(t) - i <= max(3500, .35 * len(t))]
    c = re.search(r"\sCategories: [^\n]{0,6000}?DCPD Number", t, re.S)
    ends = n[:1] + ([c.start()] if c else [])
    if ends: t = t[:min(ends)]
    t = re.sub(r"\[\[Page [^\]]*\]\]", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def main():
    xl, rec, scan, out, *docs = sys.argv[1:]
    s = pd.read_excel(xl); s["date"] = s.date.astype(str).str[:10]
    m = pd.read_csv(rec); m = m[m.doc_id.notna()].set_index("link")
    need, D = set(m.doc_id), {}
    for f in docs:
        for l in open(f):
            d = json.loads(l)
            if d["id"] in need and d["text"] and "Page Not Found" not in d["text"][:3000]: D[d["id"]] = d["text"]
    S = {(r := json.loads(l))["link"]: r for l in open(scan)}
    n = 0
    with open(out, "w") as f:
        for r in s.itertuples():
            if r.link in m.index:
                x = m.loc[r.link]; raw = D[x.doc_id]; t = clean(raw)
                rec_ = dict(source="govinfo text", doc=x.doc_id, share=float(x.share_words), raw_words=len(raw.split()))
            elif r.link in S:
                x = S[r.link]; t = x["text"]
                rec_ = dict(source="scanned volume", doc=x["volume"], share=x["share_words"])
            else: continue
            f.write(json.dumps(dict(link=r.link, date=r.date, president=r.president, score=r.score,
                                    slug=r.link.rstrip("/").split("/")[-1], **rec_, n_words=len(t.split()), text=t), ensure_ascii=False) + "\n"); n += 1
    print(n, "speeches written of", (s.date.str[:4].astype(int) <= 2019).sum(), "through 2019")

if __name__ == "__main__": main()
