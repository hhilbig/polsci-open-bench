#!/usr/bin/env python3
"""Collect US presidential speech texts, 1991 to 2019, from govinfo.gov (Public Papers of the
Presidents to 2016, Daily Compilation of Presidential Documents from 2017). Standard library only.

Writes one JSON line per document (id, package, title, date, text) to OUT/docs.jsonl. Rerunning the
same command skips documents already saved. One request at a time, PAUSE seconds apart.
Usage: python3 04_collect_speeches.py OUT [--limit N] [--daily-only FIRST LAST]
--daily-only collects just the Daily Compilation for those years (used to fill gaps in 2009 to 2016).
"""
import argparse, html, json, re, time, urllib.error, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE, PAUSE, M = "https://www.govinfo.gov", 0.7, "{http://www.loc.gov/mods/v3}"
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--limit", type=int, default=0)
p.add_argument("--daily-only", type=int, nargs=2)
a = p.parse_args()
out = Path(a.out); (out / "mods").mkdir(parents=True, exist_ok=True)

def get(url, tries=6):
    for k in range(tries):
        time.sleep(PAUSE)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-fetch"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except OSError as e:
            err = e
        time.sleep(20 * (k + 1))
    raise SystemExit(f"stopped: {url} failed {tries} times ({err})")

def packages(coll, year):
    x = get(f"{BASE}/sitemap/{coll}_{year}_sitemap.xml") or ""
    return sorted(set(re.findall(rf"/app/details/({coll}-[^<]+)", x)))

def text_of(page):
    page = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", page)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(re.sub(r"(?s)<[^>]+>", "", page))).strip()

todo = []
for y in range(1991, 2017) if not a.daily_only else ():
    for pkg in packages("PPP", y):
        if "PHOTOS" in pkg:
            continue
        f = out / "mods" / f"{pkg}.xml"
        if not f.exists():
            x = get(f"{BASE}/metadata/pkg/{pkg}/mods.xml")
            if x is None:
                print("no index for", pkg, flush=True); continue
            f.write_text(x, encoding="utf-8")
        n = 0
        for r in ET.parse(f).getroot().iter(f"{M}relatedItem"):
            if r.get("type") != "constituent" or not r.get("ID"):
                continue
            title = " ".join(t.text or "" for t in r.findall(f"{M}titleInfo/{M}title"))
            d = re.search(r"\b((?:19|20)\d\d-\d\d-\d\d)\b", " | ".join(t.text or "" for t in r.iter()))
            gid = r.get("ID").removeprefix("id-")
            todo.append((gid, pkg, title, d.group(1) if d else "", f"{BASE}/content/pkg/{pkg}/html/{gid}.htm")); n += 1
        print(pkg, n, "documents", flush=True)
first, last = a.daily_only or (2017, 2019)
for y in range(first, last + 1):
    for pkg in packages("DCPD", y):
        todo.append((pkg, pkg, "", "", f"{BASE}/content/pkg/{pkg}/html/{pkg}.htm"))
print(len(todo), "documents listed", flush=True)

path = out / "docs.jsonl"
done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
todo = [t for t in todo if t[0] not in done]
if a.limit:
    todo = todo[:: max(1, len(todo) // a.limit)][: a.limit]
t0, missing = time.time(), 0
with open(path, "a", encoding="utf-8") as fh:
    for i, (gid, pkg, title, d, url) in enumerate(todo, 1):
        page = get(url)
        missing += page is None
        fh.write(json.dumps({"id": gid, "package": pkg, "title": title, "date": d,
                             "text": text_of(page) if page else None}, ensure_ascii=False) + "\n")
        fh.flush()
        if i % 100 == 0 or i == len(todo):
            r = i / (time.time() - t0)
            print(f"{i}/{len(todo)} | {r:.2f}/s | {(len(todo) - i) / r / 60:.0f} min left | not found {missing}", flush=True)
print("COMPLETE", flush=True)
