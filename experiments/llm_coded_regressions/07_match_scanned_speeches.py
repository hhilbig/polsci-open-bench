#!/usr/bin/env python3
"""Find the paper's pre-1992 speeches in the text of the scanned Public Papers volumes.

A speech is located where its date is printed as a heading (month day, year) and at least 70% of the
title words in the paper's link occur in the seven lines around it (scanning errors tolerated). Its
text runs from that date to the next heading, without page headers, the editors' closing note and the
next title. TXT_DIR holds the default `pdftotext` output of 05_download_scanned_volumes.sh. Contents pages are excluded by requiring 40+ words.
Usage: python3 07_match_scanned_speeches.py speeches.xlsx TXT_DIR OUT.jsonl
"""
import json, re, sys
from collections import defaultdict
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

STOP = set("the a an of and in on at to for with by from s his".split())
def toks(s):
    s = re.sub(r"['’`]s\b", "s", s.lower()); s = re.sub(r"(?<=\w)['’`.](?=\w)", "", s)
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP}
MON = "January February March April May June July August September October November December".split()
NUM = re.compile(r"^\s*\d{1,4}[a-z]?\W{0,3}\s+(\S{1,2}\s+)?[\"“\[(]?[A-Z][a-z]")

OCR = {"1": "[1iIlJ!]", "0": "[0oO]", "5": "[5S]", "6": "[6b]", "8": "[8B]", "9": "[9g]"}   # digits as misread in the scans
END = re.compile(r"^(Appendix [A-D]\b|INDEX$)")
HEADER = re.compile(r"^\W*(\[?\d{1,4}\]?|(\[?\d{1,4}\]? *)?(Public Papers of the Presidents.{0,12}|.{0,45}Administration of .{5,30}, *\d{4}.{0,14}|.{3,30}, 19\d\d *\W{0,3}[A-Z][a-z]{2,8}\.? \d{1,2}.{0,12}|[A-Z][a-z]{2,8}\.? \d{1,2} *(\[?\d+\]?)?))\W*$")
NOTE = re.compile(r"^\W{0,2}(NOTE|Note|note|NOTE|N OTE) ?[:;.] ")
PRES = re.compile(r"^\W*(\S{1,4} )?(Harry S\.? Truman|Dwight D\.? Eisenhower|John F\.? Kennedy|Lyndon B\.? Johnson|Richard (M\. )?Nixon|Gerald R\.? Ford|Jimmy Carter|Ronald Reagan|George (H\.? ?W\.? )?Bush),? ?\S{0,6}(\W.{0,14})?$")
# first line of an editors' note whose "NOTE:" label the scan has moved or lost
UNLAB = re.compile(r"^(The President(’s|'s)? (spoke|was met|was introduced|referred|remarks|opening|first word)|In (the course of )?his (opening |closing )?(remarks|words|response)|President \w+(’s|'s) .{0,60}news|(The|This) (address|ceremony|toasts?|exchange|interview|remarks|news conference|broadcast|luncheon|dinner|meeting|group|text) .{0,60}(was|were|began|took place|at a)\b)")
SPOKE = re.compile(r"^(\W{0,2}(NOTE|Note|note|N OTE) ?[:;.] ?)?(The President (proposed (the|this|his) toast|spoke (at|in|from|to|by|on|before|shortly|following|via)\b)|President (Truman|Eisenhower|Kennedy|Johnson|Nixon|Ford|Carter|Reagan|Bush) spoke at |In the course of his remarks on |President \w+(’s|'s) .{3,60}news conference was|The (address|remarks|exchange|ceremony|interview|news conference|President(’s|'s) \w+ news conference) .{0,40}(began|was held|were recorded|was recorded|was broadcast) )")
STARTER = re.compile(r"^\W{0,3}(\d{1,4}[a-z]?\W{0,4} ?)?(Remarks|Rear Platform|Informal|Statement|Address|Letter|Message|Special Message|Annual|Memorandum|Radio|Television|Toasts?|Telegram|Cablegram|Joint|Exchange|Interview|Veto|Executive Order|Proclamation|Citation|Directive|White House|Nomination|Appointment|Announcement|Question|Excerpts?|Introduct|Transcript|Memorial|Inaugural|Commencement|Welcoming|Reorganization|Digest|The President[’']s (News|Special|Toast|Farewell|Remarks|Weekly|Radio)|Text of|Filmed|Recorded|Videotaped|Swearing|Dedication)")

def clean(L):
    """Speech text: no page headers or closing note, words split at line ends joined, next title dropped."""
    L = [x for x in L if x and not HEADER.match(x) and not PRES.match(x)]
    w = [len(x.split()) for x in L]; n = [i for i, x in enumerate(L) if NOTE.match(x + " ")]
    # the scan sometimes puts the "note:" label far above its place, so cut only a short final part
    n = [i for i in n if 0 < i and sum(w[i:]) <= max(150, .25 * sum(w))]
    u = [i for i in range(1, len(L)) if UNLAB.match(L[i]) and re.search(r"[.!?\])\"”’']$", L[i - 1]) and sum(w[i:]) <= max(150, .25 * sum(w))]
    if u and (not n or u[0] < n[0]): n = [u[0]] + n
    # a note that says where the President spoke always follows the speech, so what comes after it is another item
    v = [i for i in range(1, len(L)) if SPOKE.match(" ".join(L[i:i + 3])) and sum(w[:i]) >= 40
         and any(re.search(r"[.!?\])\"”’']$", L[q]) for q in (i - 1, i - 2) if q >= 0)]
    if v and (not n or v[0] < n[0]): n = [v[0]] + n
    if n: L = L[:n[0]]
    else:
        L = [x for x in L if not re.match(r"^\W*n ?ote ?\W*$", x, re.I)]
        k = next((i for i in range(len(L), max(0, len(L) - 9), -1) if re.search(r"[.!?][\"”’')\]]*$", L[i - 1])), len(L)); L = L[:k]
    t = "\n".join(L); return re.sub(r"(?<=[A-Za-z])[\u00ad\u00ac]\s*\n?\s*", "", t)
def num(x):
    x = x.translate(str.maketrans("lIiJ!oOSbBg", "11111005689")); return int(x) if x.isdigit() else 0

def share(a, b):
    n = 0
    for w in a:
        n += w in b or (len(w) > 3 and any(abs(len(w) - len(v)) < 3 and SequenceMatcher(None, w, v).ratio() >= .8 for v in b))
    return n / max(1, len(a))

def title(L, i, dre):
    """The heading that ends in the date on line i: up to 5 text lines back, not past a number, note, date or sentence."""
    t = [L[i]]
    if NUM.match(L[i]): return t[0]
    alone, n = len(L[i].split()) < 5, 0
    for k in range(i - 1, max(-1, i - 12), -1):
        x = L[k]
        if not x: continue
        if re.match(r"^\W*n ?ote ?\W*$", x, re.I): break       # the label alone, moved here by the scan
        if NOTE.match(x + " "): return ""                      # a date inside an editors' note
        n += 1
        if n > 5 or dre.search(x) or HEADER.match(x): break
        if re.search(r"[.?!]$", x) and not re.search(r"\b([A-Z]|St|Mr|Mrs|Dr|Jr|Sr)\.$", x) and not (alone and n == 1): break
        t.insert(0, x)
        if NUM.match(x): break
    return " ".join(t)

FOOT = set("on of dated and to from through since until by the for in effective ending or".split())

# Read by hand: here the next item's heading looks like a footnote date, so the date rules in starts() are not applied.
NEXT_ITEM = {'remarks-the-national-defense-executive-reserve-conference',
             'remarks-fundraising-luncheon-for-senatorial-candidate-bill-cabaniss-birmingham-alabama',
             'remarks-following-the-acceptance-the-resignation-secretary-hobby',
             'remarks-the-swearing-frederick-c-belen-deputy-postmaster-general-and-william-mcmillan',
             'remarks-introducing-prime-minister-macmillan-the-johns-hopkins-university-commencement'}

def starts(L, dre, years):
    """Lines where a printed item begins: a heading word or item number, up to 6 lines before a date line.
    The date is matched loosely here, since the scan misreads days and years ("June g, 1948", "April 20, 965")."""
    loose = re.compile(r"(?:^|[\s.])(" + "|".join(MON).replace("J", "[JIl]") + r")[.,]? ?\S{1,3}[.,]* ?\S{3,5}$")
    out = set()
    for i, x in enumerate(L):
        m = dre.search(x) or loose.search(x)
        if len(x) > 110 or not m: continue
        # a date inside a sentence or from another year belongs to a footnote, not to a heading
        y = re.search(r"(1[89]\d\d)\W*$", x)
        if years and y and int(y[1]) not in years: continue
        b = (x[:m.start(1)] or next((L[q] for q in range(i - 1, max(-1, i - 4), -1) if L[q]), "")).split()
        if years and b and b[-1].lower() in FOOT and not re.search(r"(?i)(conference|statement|message|address|remarks) of$", " ".join(b)): continue
        n = 0
        for k in range(i, max(-1, i - 12), -1):
            if not L[k]: continue
            n += 1
            if n > 6: break
            if STARTER.match(L[k]) or NUM.match(L[k]) and k < i:
                b = next((L[q] for q in range(k - 1, max(-1, k - 6), -1) if L[q]), "")
                # a heading follows a finished sentence, a note label, a page header or a short line, not running text
                if re.match(r"\W{0,3}\d", L[k]) and STARTER.match(L[k]) or re.search(r"[.!?:\])\"”’'\d]$", b) or len(b.split()) <= 5: out.add(k); break
            if n > 2 and re.search(r"[.?!]$", L[k]) and not re.search(r"\b([A-Z]|St|Mr|Mrs|Dr|Jr|Sr)\.$", L[k]): break
    return out

def volume(args):
    path, year, sp = args
    L = Path(path).read_text(encoding="utf-8", errors="ignore").replace("\f", "\n").split("\n")
    L = [x.strip() for x in L]
    yr = "|".join("".join(OCR.get(c, c) for c in str(y)) for y in (year, year + 1))
    dre = re.compile(r"(?:^|\s)(" + "|".join(MON).replace("J", "[JIl]") + r")[.,]? ?([\dlIiOo]{1,2})[.,]+ ?(" + yr + r")\W{0,3}$")
    at = defaultdict(list); heads = []
    for i, x in enumerate(L):
        m = dre.search(x)
        if m and len(x) < 110: at[(num(m[3]), MON.index("J" + m[1][1:] if m[1][0] in "Il" else m[1]) + 1, num(m[2]))].append(i)
        elif END.match(x): heads.append(i)
    dates = [i for v in at.values() for i in v]
    listed = {i for i in dates if sum(abs(i - k) <= 8 for k in dates) >= 4}      # contents pages
    front = [i for i in listed if i < len(L) * .08]; listed |= set(range(max(front, default=0) + 1))
    plain = sorted(set(heads) | starts(L, dre, None))
    heads = sorted(set(heads) | starts(L, dre, (year, year + 1))); cand = []
    for k, (d, a, slug) in enumerate(sp):
        for i in at.get((d.year, d.month, d.day), ()):
            if i in listed: continue
            s = share(a, toks(title(L, i, dre)))
            if s < .7: continue
            j = next((h for h in (plain if slug in NEXT_ITEM else heads) if h > i), len(L)); text = clean(L[i + 1: j])
            if len(text.split()) >= 40: cand.append((s, k, i, text))
    cand.sort(key=lambda c: (-round(c[0], 1), -len(c[3]))); usedk, usedi, out = set(), set(), []
    for s, k, i, text in cand:
        if k in usedk or i in usedi: continue
        usedk.add(k); usedi.add(i); out.append((k, s, i, text))
    return path, out

if __name__ == "__main__":
    sp = pd.read_excel(sys.argv[1]); sp["date"] = pd.to_datetime(sp["date"]); sp = sp[sp.date.dt.year <= 1991].copy()
    sp["slug"] = sp.link.str.rstrip("/").str.rsplit("/", n=1).str[1].str.replace(r"-\d{1,4}$", "", regex=True)
    files = defaultdict(list)
    for f in sorted(Path(sys.argv[2]).glob("PPP-*.txt")): files[int(f.name[4:8])].append(str(f))
    jobs, ids = [], {}
    for y, fs in files.items():                     # some volumes run into the following year
        g = sp[sp.date.dt.year.isin([y, y + 1])]; ids[y] = list(g.index)
        jobs += [(f, y, [(d, toks(s.replace("-", " ")), s) for d, s in zip(g.date, g.slug)]) for f in fs]
    best = {}
    with Pool(6) as p:
        for path, out in p.imap_unordered(volume, jobs):
            y = int(Path(path).name[4:8])
            for k, s, i, text in out:
                r = ids[y][k]
                if r not in best or (round(s, 1), len(text)) > (round(best[r][0], 1), len(best[r][3])): best[r] = (s, Path(path).stem, i, text)
    with open(sys.argv[3], "w", encoding="utf-8") as fh:
        for r, (s, v, i, text) in sorted(best.items()):
            fh.write(json.dumps({"link": sp.link[r], "date": str(sp.date[r].date()), "slug": sp.slug[r], "volume": v,
                                 "line": i, "share_words": round(s, 3), "n_words": len(text.split()), "text": text}, ensure_ascii=False) + "\n")
    sp["found"] = sp.index.isin(list(best)); q = sp[sp.date.dt.year.isin(files)]
    t = q.groupby(q.date.dt.year).found.agg(["size", "mean"])
    print(f"found {q.found.sum()} of {len(q)}"); print({y: (int(a), round(b, 2)) for y, a, b in t.itertuples()})
    q[~q.found][["date", "slug"]].to_csv(sys.argv[3] + ".missing.csv", index=False)
