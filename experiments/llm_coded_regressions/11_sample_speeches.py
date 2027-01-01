"""Draw speeches for coding: one random speech per president and month in each wave, without replacement.
Usage: 11_sample_speeches.py final.jsonl panel.csv WAVE OUT.jsonl
The order within a month comes from a hash of the link, so adding years later never changes the draw elsewhere.
Only months that enter the paper's panel are used. Texts under 40 words or without speech text are left out."""
import sys, json, csv, hashlib, collections
fin, panel, wave, out = sys.argv[1:]; wave = int(wave); SEED = "20261231"
P = {}
for r in csv.DictReader(open(panel)): P[(r["president"].split()[-1], int(r["year"]), int(r["month"]))] = r["president"]
g = collections.defaultdict(list); skip = 0
for l in open(fin):
    r = json.loads(l)
    if r["n_words"] < 40 or r["text"].startswith("[Public Papers") : skip += 1; continue
    k = (r["president"].split()[-1], int(r["date"][:4]), int(r["date"][5:7]))
    g[k].append(r)
def key(r): return hashlib.sha256((SEED + r["link"]).encode()).hexdigest()
n = w = 0
with open(out, "w") as f:
    for k in sorted(g, key=lambda k: k[1:]):
        v = sorted(g[k], key=key)
        if k in P and len(v) >= wave:
            r = v[wave - 1]; f.write(json.dumps({"id": r["link"], "text": r["text"]}, ensure_ascii=False) + "\n"); n += 1; w += r["n_words"]
print("months with speeches", len(g), "| in the panel", sum(k in P for k in g), "of", len(P), "| skipped texts", skip, "| wave", wave, ":", n, "speeches,", w, "words")
print("panel months without any speech:", collections.Counter(k[1] for k in P if k not in g))
