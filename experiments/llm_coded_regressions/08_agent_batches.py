#!/usr/bin/env python3
"""Split texts into blinded batch files for agent coders, and collect their labels.

  08_agent_batches.py make ITEMS.jsonl DIR MAX_ITEMS MAX_WORDS [SEED]
  08_agent_batches.py collect DIR LABEL,LABEL,... OUT.csv

ITEMS has {"id", "text"}. DIR/in/bNNN.txt holds shuffled texts under running numbers only; the
key from number to id is DIR/key.csv, which coders are not told about. Coders write DIR/out/bNNN.tsv
with "number<TAB>label". Collect accepts a batch only if it has exactly its own numbers and valid labels.
"""
import csv, json, random, sys, textwrap
from pathlib import Path

def make(items, d, max_items, max_words, seed=20261231):
    d = Path(d); (d / "in").mkdir(parents=True); (d / "out").mkdir()
    rows = [json.loads(l) for l in open(items)]
    random.Random(int(seed)).shuffle(rows)
    batches, words = [[]], 0
    for i, r in enumerate(rows, 1):
        n = len(r["text"].split())
        if batches[-1] and (len(batches[-1]) >= int(max_items) or words + n > int(max_words)):
            batches.append([]); words = 0
        batches[-1].append((i, r)); words += n
    with open(d / "key.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["number", "batch", "id"])
        for b, rs in enumerate(batches, 1):
            w.writerows([i, f"b{b:03d}", r["id"]] for i, r in rs)
            out = []
            for i, r in rs:      # wrap: the coders' file reader cuts lines at 2,000 characters
                body = "\n".join(textwrap.fill(p, 400) for p in r["text"].split("\n") if p.strip())
                out.append(f"=== TEXT {i} ===\n{body}\n")
            (d / "in" / f"b{b:03d}.txt").write_text("\n".join(out))
    print(len(rows), "texts in", len(batches), "batches")

def collect(d, labels, out):
    d, ok = Path(d), set(labels.split(",")); want, res, bad = {}, [], []
    for r in csv.DictReader(open(d / "key.csv")): want.setdefault(r["batch"], {})[r["number"]] = r["id"]
    for b, k in want.items():
        f = d / "out" / f"{b}.tsv"
        got = [l.strip().split("\t") for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
        if len(got) != len(k) or {g[0] for g in got} != set(k) or any(len(g) != 2 or g[1] not in ok for g in got):
            bad.append((b, len(got), len(k))); continue
        res += [(k[n], lab, b) for n, lab in got]
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "label", "batch"]); w.writerows(res)
    print(len(res), "labels;", len(bad), "batches to redo:", bad[:40])

{"make": make, "collect": collect}[sys.argv[1]](*sys.argv[2:])
