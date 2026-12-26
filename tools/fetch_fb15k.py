"""Fetch FB15k-237 (Bordes et al.; Toutanova & Chen's filtered set) into data/fb15k237/.

    python3 tools/fetch_fb15k.py

Files are the six text files of the DeepGraphLearning/KnowledgeGraphEmbedding
mirror of FB15k-237, pinned by size and sha256 in eval/fb15k_files.json.  The
corpus is the union of train/valid/test (310,116 triples over 14,541 entities and
237 relations), tokenised as e<id> r<id> e<id> . ; the *world* is that full graph,
the *corpus* a seeded fraction of its triples (tools/eval_kg.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "fb15k237")
EVAL = os.path.join(ROOT, "eval")
BASE = ("https://raw.githubusercontent.com/DeepGraphLearning/"
        "KnowledgeGraphEmbedding/master/data/FB15k-237/")
FILES = ("entities.dict", "relations.dict", "train.txt", "valid.txt", "test.txt", "README.txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, tries=5):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        for _ in range(tries):
            try:
                with urllib.request.urlopen(BASE + name, timeout=120) as r:
                    with open(path, "wb") as f:
                        f.write(r.read())
                break
            except Exception as e:  # noqa: BLE001
                print("retry %s: %s" % (name, e))
        else:
            raise SystemExit("could not download " + name)
    return path


def main():
    meta = {}
    for name in FILES:
        p = fetch(name)
        meta[name] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    os.makedirs(EVAL, exist_ok=True)
    with open(os.path.join(EVAL, "fb15k_files.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for k, v in meta.items():
        print("%-16s %10d  %s" % (k, v["bytes"], v["sha256"][:16]))


if __name__ == "__main__":
    main()
