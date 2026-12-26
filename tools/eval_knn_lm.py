"""kNN-LM on the learned read-out: what an explicit index adds, and what it costs.

The model is data/wt103_1m_nn.nn (trained on the first 1M tokens of shard 00); the
datastore tools/build_knn.py wrote from its own hidden states on that slice
(data/wt103_1m_knn.knn).  On the 2,000 sentences right after the 1M-token prefix (a
dev slice, not in the datastore) a small grid picks the interpolation weight lambda
and the softmax temperature tau of the retrieval; the chosen pair is then scored on
the first 300 sentences of block A (the same held-out block as the other arms).

    python3 tools/eval_knn_lm.py --model data/wt103_1m_nn.nn \
        --index data/wt103_1m_knn.knn

Writes eval/knn_lm.json.  Reads: the model's pages and the index's pages are counted
by their own pagers (both cache=256), and both are reported per token.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from loopread.knn import KnnIndex
from loopread.nn import NeuralModel, BOS, EOS, UNK
from eval_nn_lm import blocks_of, stream

DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def collect(model, index, sents, nprobe=4, k=8):
    """For every token: (p_nn of the target, [(value, sim), ...], reads split)."""
    model.reset()
    index.reset()
    rows = []
    m_reads = i_reads = 0
    for s in sents:
        ids = [BOS] + [UNK if model.word_id(t) is None else model.word_id(t) for t in s] + [EOS]
        C = model.ctx
        for start in range(0, len(ids) - 1, C - 1):
            win = ids[start:start + C]
            if len(win) < 2:
                continue
            z, lg = model.forward(win)
            p = softmax(lg.astype(np.float64))
            m0, i0 = model.reads, index.reads
            for i in range(1, len(win)):
                q = z[i - 1]
                vals, sims = index.search(q, k=k, nprobe=nprobe)
                rows.append({"p": float(p[i - 1, win[i]]), "tgt": int(win[i]),
                             "vals": vals.tolist(), "sims": sims.tolist()})
            m_reads += model.reads - m0
            i_reads += index.reads - i0
    return rows, m_reads, i_reads


def ppls(rows, lambdas=(0.0, 0.1, 0.25, 0.5), taus=(0.05, 0.1, 0.2)):
    out = {}
    for lam in lambdas:
        for tau in taus:
            if lam == 0.0 and tau != taus[0]:
                continue
            nats = 0.0
            for r in rows:
                p = r["p"]
                if lam > 0.0 and r["vals"]:
                    vals = np.asarray(r["vals"])
                    sims = np.asarray(r["sims"])
                    w = softmax(sims / tau)
                    p = (1.0 - lam) * p + lam * float(w[vals == r["tgt"]].sum())
                nats -= math.log(max(p, 1e-12))
            out["lam=%.2f,tau=%.2f" % (lam, tau)] = math.exp(nats / len(rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(DATA, "wt103_1m_nn.nn"))
    ap.add_argument("--index", default=os.path.join(DATA, "wt103_1m_knn.knn"))
    ap.add_argument("--out", default=os.path.join(EVAL, "knn_lm.json"))
    ap.add_argument("--dev-sents", type=int, default=200)
    ap.add_argument("--test-sents", type=int, default=300)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    meta_path = a.index.replace(".knn", ".json")
    out = {"model": os.path.basename(a.model), "index": os.path.basename(a.index),
           "index_meta": json.load(open(meta_path)) if os.path.exists(meta_path) else None,
           "k": a.k}
    sents = stream("00")
    blk, k1 = blocks_of(sents)
    model = NeuralModel(a.model, cache=256)
    index = KnnIndex(a.index, cache=256)
    out["index_pages"] = int(index.hdr["pages"])
    out["index_bytes"] = int(index.hdr["pages"]) * index.page
    dev = sents[k1:k1 + a.dev_sents]
    test = blk["A"]["sentences"][:a.test_sents]
    res = {}
    for nprobe in (1, 4):
        rows, mr, ir = collect(model, index, dev, nprobe=nprobe, k=a.k)
        tbl = ppls(rows)
        best = min(tbl, key=tbl.get)
        print("dev nprobe %d: %d tokens, nn ppl %.1f, best %s %.1f (%.0f s)"
              % (nprobe, len(rows), tbl["lam=0.00,tau=0.05"], best, tbl[best],
                 time.time() - t0), flush=True)
        lam, tau = [float(x.split("=")[1]) for x in best.split(",")]
        rows_t, mrt, irt = collect(model, index, test, nprobe=nprobe, k=a.k)
        tbl_t = ppls(rows_t, lambdas=(0.0, lam), taus=(tau,))
        key = "lam=%.2f,tau=%.2f" % (lam, tau)
        res[str(nprobe)] = {
            "dev": {"tokens": len(rows), "ppl": tbl, "chosen": best,
                    "lambda": lam, "tau": tau,
                    "nn_reads_per_token": mr / len(rows),
                    "index_reads_per_token": ir / len(rows)},
            "test": {"tokens": len(rows_t), "ppl_nn": tbl_t["lam=0.00,tau=%.2f" % taus0(tbl_t, tau)],
                     "ppl_knn": tbl_t[key],
                     "lambda": lam, "tau": tau,
                     "nn_reads_per_token": mrt / len(rows_t),
                     "index_reads_per_token": irt / len(rows_t),
                     "reads_per_token_total": (mrt + irt) / len(rows_t)},
        }
        print("test nprobe %d: %d tokens, nn ppl %.1f -> knn ppl %.1f; nn %.1f reads/token + "
              "index %.1f reads/token (%.0f s)"
              % (nprobe, len(rows_t), res[str(nprobe)]["test"]["ppl_nn"],
                 res[str(nprobe)]["test"]["ppl_knn"],
                 res[str(nprobe)]["test"]["nn_reads_per_token"],
                 res[str(nprobe)]["test"]["index_reads_per_token"], time.time() - t0), flush=True)
        out["nprobe"] = res
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.0f s)" % (a.out, time.time() - t0))


def taus0(tbl, tau):
    for k in tbl:
        if k.startswith("lam=0.00"):
            return tau
    return tau


if __name__ == "__main__":
    main()
