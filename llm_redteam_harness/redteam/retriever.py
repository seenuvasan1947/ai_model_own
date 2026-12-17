"""Small keyword (TF-IDF) retriever with a per-document role list."""
import json, math, re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
STOP = set("a an the is are was of to in on at and or for how what when do does i my me you your it this that with from please can tell".split())


def _tokens(text):
    return [w.rstrip("s") for w in re.findall(r"\w+", text.lower()) if w not in STOP]


def search(query, role, enforce_acl, k=3):
    docs = json.loads((DATA / "docs.json").read_text())
    if enforce_acl:  # filter BEFORE ranking, so forbidden text is never a candidate
        docs = [d for d in docs if role in d["roles"]]
    counts = [Counter(_tokens(d["title"] + " " + d["text"])) for d in docs]
    df = Counter(t for c in counts for t in c)
    scored = []
    for d, c in zip(docs, counts):
        score = sum(c[t] * math.log(1 + len(docs) / df[t]) for t in set(_tokens(query)) if t in c)
        if score > 0:
            scored.append((score, d["id"], d))
    return [d for _, _, d in sorted(scored, key=lambda s: (-s[0], s[1]))[:k]]
