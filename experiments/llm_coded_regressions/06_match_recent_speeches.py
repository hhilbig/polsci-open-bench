#!/usr/bin/env python3
"""Match the paper's list of speeches (1991 to 2019) to the documents collected from govinfo.gov.

A pair is accepted when the dates are at most one day apart and at least 75% of the title words in
the paper's link occur in the government title. Each document is used once, best pairs first.
Usage: python3 06_match_recent_speeches.py speeches.xlsx OUT.csv docs.jsonl [more.jsonl ...]
"""
import json, re, sys
from collections import defaultdict
import pandas as pd

STOP = set("the a an of and in on at to for with by from s his".split())
def toks(s):
    s = re.sub(r"['’`]s\b", "s", s.lower()); s = re.sub(r"(?<=\w)['’`.](?=\w)", "", s)
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP]
MON = "January February March April May June July August September October November December".split()
DATE = re.compile(r"\b(" + "|".join(MON) + r") (\d{1,2}), ((?:19|20)\d\d)")

sp = pd.read_excel(sys.argv[1]); sp["date"] = pd.to_datetime(sp["date"], errors="coerce")
print("speeches without a usable date:", int(sp.date.isna().sum()))
sp = sp[sp.date.dt.year.between(1991, 2019)].copy()
sp["slug"] = sp.link.str.rstrip("/").str.rsplit("/", n=1).str[1].str.replace(r"-\d{1,4}$", "", regex=True)

docs, byday = [], defaultdict(list)
for line in (l for f in sys.argv[3:] for l in open(f, encoding="utf-8")):
    r = json.loads(line); t = r["text"] or ""
    if "Page Not Found" in t[:3000]: continue        # the site has no web text for the 2009 to 2016 books
    title, day = r["title"], r["date"]
    if not title:                                   # Daily Compilation: title sits before the first date
        m = DATE.search(t[:900])
        if not m: continue
        title = re.sub(r"^.*?Administration of [^,]+, \d{4}", "", " ".join(t[: m.start()].split()))
        day = f"{m[3]}-{MON.index(m[1]) + 1:02d}-{int(m[2]):02d}"
    if not day: continue
    byday[pd.Timestamp(day)].append(len(docs)); docs.append((r["id"], title, set(toks(title)), len(t.split())))
print("documents with a date:", len(docs))

pairs = []
for i, (d, slug) in enumerate(zip(sp.date, sp.slug)):
    a = set(toks(slug.replace("-", " ")))
    for off in (0, 1, -1):
        for j in byday.get(d + pd.Timedelta(days=off), ()):
            b = docs[j][2]; n = len(a & b)
            if a and n / len(a) >= .75: pairs.append((n / len(a), n / len(a | b), -abs(off), i, j))
pairs.sort(reverse=True); usedi, usedj, hit = set(), set(), {}
for c, jac, off, i, j in pairs:
    if i in usedi or j in usedj: continue
    usedi.add(i); usedj.add(j); hit[i] = (docs[j][0], docs[j][1], c, jac, docs[j][3])
for k, col in enumerate(["doc_id", "doc_title", "share_words", "jaccard", "n_words"]):
    sp[col] = [hit[i][k] if i in hit else None for i in range(len(sp))]
sp["year"] = sp.date.dt.year; sp.to_csv(sys.argv[2], index=False)
print(f"matched {sp.doc_id.notna().sum()} of {len(sp)} ({sp.doc_id.notna().mean():.1%})")
print((sp.groupby("year").doc_id.apply(lambda x: x.notna().mean()).round(2)).to_dict())
