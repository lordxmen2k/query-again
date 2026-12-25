"""Do the held-out blocks share an article with the training prefix?

The sentence streams of tools/eval_lm_cross.py are cut inside a shard of
WikiText-103 raw text, which is ordered by Wikipedia article.  A block that begins
inside an article whose earlier sentences are in the training prefix would be a
mild within-article continuation.  This script measures it: for each shard it finds
the article each sentence belongs to (the last line that is a level-1 heading,
"= Title ="), and counts the sentences of block A and block B whose article also
has a sentence before the end of the 4M-token prefix.

Run:  python3 tools/check_overlap.py 00
      python3 tools/check_overlap.py 01
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loopread.text import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")
ROWS = 120000
BLOCK = 2000
OFFSET = 30000
_HEAD = re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")


def parquet(which):
    for name in ("train-000%s-of-00002.parquet" % which, "train-%s.parquet" % which):
        p = os.path.join(DATA, "parquet", name)
        if os.path.exists(p):
            return p
    raise SystemExit("shard %s missing" % which)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "00"
    import polars as pl
    rows = pl.scan_parquet(parquet(which)).head(ROWS).collect()["text"].to_list()
    sent_article = []
    cur = None
    cum = 0
    marks = []
    for line in rows:
        m = _HEAD.match(line)
        if m:
            cur = m.group(1).strip()
        sents = split_sentences(line)
        for s in sents:
            sent_article.append(cur)
            cum += len(s) + 1
            if cum >= 4_000_000 and not marks:
                marks.append(len(sent_article))
    k4 = marks[0] if marks else len(sent_article)
    out = {"shard": which, "sentences": len(sent_article), "tokens": cum, "k4": k4,
           "blocks": {}}
    train_articles = set(a for a in sent_article[:k4] if a is not None)
    for name, start in (("A", k4), ("B", k4 + OFFSET)):
        seg = sent_article[start:start + BLOCK]
        in_train = sum(1 for a in seg if a in train_articles)
        articles = set(a for a in seg if a is not None)
        first = seg[0]
        first_start = None
        for i in range(start, 0, -1):
            if sent_article[i] != first:
                first_start = i
                break
        out["blocks"][name] = {
            "start": start, "sentences": len(seg), "in_train_article": in_train,
            "share": in_train / max(1, len(seg)), "distinct_articles": len(articles),
            "first_article": first, "first_article_starts_before_block": first_start,
            "first_article_in_train": bool(first in train_articles),
            "train_articles": len(train_articles),
        }
        print("shard %s block %s: %d/%d sentences in an article seen in training (%.1f%%); "
              "first article %r seen in training: %s; %d distinct articles"
              % (which, name, in_train, len(seg), 100 * in_train / max(1, len(seg)),
                 first, bool(first in train_articles), len(articles)), flush=True)
    path = os.path.join(EVAL, "lm_overlap.json")
    old = {}
    if os.path.exists(path):
        old = json.load(open(path))
    old["shard_" + which] = out
    with open(path, "w") as f:
        json.dump(old, f, indent=1)


if __name__ == "__main__":
    main()
