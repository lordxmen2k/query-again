"""Build a kNN datastore (loopread.knn) from a .nn read-out and a corpus.

    python3 tools/build_knn.py --model data/wt103_1m_nn.nn --corpus data/wt103_1m.txt \
        --out data/wt103_1m_knn.knn --keys 60000 --nlist 128 --iters 8 --seed 0

For every training position the key is the model's hidden state (after the final
LayerNorm) that predicts the next token, and the value is that token -- kNN-LM's
datastore, with the representation of the same model and the corpus it was trained
on.  Keys are stored as unit vectors (float16) in inverted lists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.knn import build_knn_file
from loopread.nn import BOS, EOS, UNK, NeuralModel
from loopread.text import read_sentences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", type=int, default=60000)
    ap.add_argument("--nlist", type=int, default=128)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    m = NeuralModel(a.model, cache=8192)
    sents = read_sentences(a.corpus)
    keys, vals = [], []
    n = 0
    for s in sents:
        ids = [UNK if m.word_id(t) is None else m.word_id(t) for t in s]
        seq = [BOS] + ids + [EOS]
        C = m.ctx
        for start in range(0, len(seq) - 1, C - 1):
            win = seq[start:start + C]
            if len(win) < 2:
                continue
            z = m.hidden(win)                     # [T, D]
            for i in range(1, len(win)):
                keys.append(z[i - 1].astype(np.float16))
                vals.append(win[i])
                n += 1
                if n >= a.keys:
                    break
            if n >= a.keys:
                break
        if n >= a.keys:
            break
    K = np.stack(keys).astype(np.float32)
    V = np.asarray(vals, dtype=np.int32)
    info = build_knn_file(K, V, a.out, nlist=a.nlist, iters=a.iters, seed=a.seed)
    meta = {"model": os.path.basename(a.model), "corpus": os.path.basename(a.corpus),
            "keys": int(len(V)), "dim": int(K.shape[1]), "nlist": a.nlist,
            "pages": info["pages"], "bytes": info["bytes"],
            "list_sizes": {"min": int(min(info["lists"])), "max": int(max(info["lists"])),
                           "mean": float(len(V) / a.nlist)},
            "seconds": round(time.time() - t0, 1)}
    with open(a.out.replace(".knn", ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote %s: %d keys, %d lists, %d pages (%.1f MB), %.0f s"
          % (a.out, len(V), a.nlist, info["pages"], info["bytes"] / 1e6,
             time.time() - t0))


if __name__ == "__main__":
    main()
