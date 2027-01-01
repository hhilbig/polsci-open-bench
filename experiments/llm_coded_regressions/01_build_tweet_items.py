"""Build the coding input for t'Serstevens, Cerina and Peper (2025): each distinct
Swedish tweet once, with the authors' own text preparation and system prompt
(TweetSentiment/sentiment_scoring.ipynb, function sentiment_analysis_sw).

Usage: python3 -I 01_build_tweet_items.py <translated.csv> <notebook.ipynb> <out_dir>
"""
import hashlib, json, re, sys
from pathlib import Path
import pandas as pd

src, nb, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

def preprocess(text):  # copied from the authors' notebook
    return " ".join("@user" if t.startswith("@") and len(t) > 1 else "http" if t.startswith("http") else t
                    for t in text.split(" "))

code = "\n".join("".join(c["source"]) for c in json.load(open(nb))["cells"])
m = re.search(r'def sentiment_analysis_sw.*?"content": "(.*?)"\n', code, re.S)
(out / "tweets_system.txt").write_text(m.group(1), encoding="utf-8")

d = pd.read_csv(src)
assert d.sw_text.notna().all() and d.sw_text.is_unique, "expected one row per distinct tweet"
d["id"] = [hashlib.sha256(t.encode()).hexdigest()[:20] for t in d.sw_text]
assert d.id.is_unique
d = d.sample(frac=1, random_state=20261230)  # random order, so any finished part is a random sample
with open(out / "tweets.jsonl", "w", encoding="utf-8") as f:
    for i, t in zip(d.id, d.sw_text):
        f.write(json.dumps({"id": i, "text": preprocess(t)}, ensure_ascii=False) + "\n")
print(len(d), "tweets; characters:", d.sw_text.str.len().describe()[["mean", "max"]].round().to_dict())
print(m.group(1))
