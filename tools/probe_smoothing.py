"""Probe smoothing variants on the LM dev fold, in memory, before choosing one.

Fits nothing on the test sentences; the dev fold is the same 5% (seed 0) that
loopread.model.build draws.  Prints dev perplexity for each read-out and the fitted
parameters.  Decision record: research/research_log.md.

It reads the 1M arm's training file data/wt103_1m.txt that tools/eval_lm.py writes.
The dev fold shares articles with the table (WikiText-103 is repetitive), so a dev
number is optimistic: compare variants on dev, report the chosen one on test.

Run:  python3 tools/probe_smoothing.py
"""
from __future__ import annotations

import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import (BOS, EOS, UNK, _continuation, _count, _group, _stats,
                            _vocab_of)
from loopread.text import read_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def per_token(sents, wid, ctx_lookup, size):
    """Per dev token: p1c, and for orders 2 and 3 the context's (c, tot, n) and the
    neighbour counts n1, n2, n3plus of that context, plus whether the context exists."""
    rows = {k: [] for k in ("p1", "seen2", "c2", "tot2", "n2", "n12", "n22", "n32",
                            "seen3", "c3", "tot3", "n3", "n13", "n23", "n33")}
    for s in sents:
        seq = [BOS] + [wid.get(t, UNK) for t in s] + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            b = seq[i - 1]
            p2 = ctx_lookup[0].get(b)
            if p2 is None:
                rows["seen2"].append(0.0)
                rows["c2"].append(0)
                rows["tot2"].append(1)
                rows["n12"].append(0)
                rows["n22"].append(0)
                rows["n32"].append(0)
            else:
                d = p2.get
                rows["seen2"].append(1.0)
                rows["c2"].append(d(w, 0))
                rows["tot2"].append(p2["__tot"])
                rows["n12"].append(p2["__n1"])
                rows["n22"].append(p2["__n2"])
                rows["n32"].append(p2["__n3"])
            if i >= 2:
                p3 = ctx_lookup[1].get((seq[i - 2], b))
            else:
                p3 = None
            if p3 is None:
                rows["seen3"].append(0.0)
                rows["c3"].append(0)
                rows["tot3"].append(1)
                rows["n13"].append(0)
                rows["n23"].append(0)
                rows["n33"].append(0)
            else:
                d = p3.get
                rows["seen3"].append(1.0)
                rows["c3"].append(d(w, 0))
                rows["tot3"].append(p3["__tot"])
                rows["n13"].append(p3["__n1"])
                rows["n23"].append(p3["__n2"])
                rows["n33"].append(p3["__n3"])
    return rows


def table(grouped, cont, cont_total):
    """ctx -> {w: c, __tot, __n1, __n2, __n3} for vectorised evaluation."""
    out = {}
    for k, pairs in grouped.items():
        d = {w: c for w, c in pairs}
        d["__tot"] = sum(c for _, c in pairs)
        d["__n1"] = sum(1 for _, c in pairs if c == 1)
        d["__n2"] = sum(1 for _, c in pairs if c == 2)
        d["__n3"] = sum(1 for _, c in pairs if c >= 3)
        out[k] = d
    return out


def nll(pred):
    return float(-np.log(np.maximum(pred, 1e-12)).mean())


def main():
    sents = read_sentences(os.path.join(DATA, "wt103_1m.txt"))
    idx = list(range(len(sents)))
    random.Random(0).shuffle(idx)
    k = max(1, int(len(sents) * 0.05))
    dev_set = set(idx[:k])
    dev = [sents[i] for i in range(len(sents)) if i in dev_set]
    tr = [sents[i] for i in range(len(sents)) if i not in dev_set]
    words, wid = _vocab_of(tr, 20000)
    uni, bi, tri = _count(tr, wid)
    cont = _continuation(bi)
    ctot = len(bi)
    bi_by, tri_by = _group(bi, tri)
    print("train tokens", sum(uni.values()), "dev", len(dev), "sentences",
          "bi types", len(bi), "tri types", len(tri))

    rows = per_token(dev, wid, (table(bi_by, cont, ctot), table(tri_by, cont, ctot)), 20000)
    p1c = np.array([cont.get(w, 0) for s in dev
                    for w in ([BOS] + [wid.get(t, UNK) for t in s] + [EOS])[1:]]) / ctot
    p1r = np.array([uni.get(w, 0) for s in dev
                    for w in ([BOS] + [wid.get(t, UNK) for t in s] + [EOS])[1:]]) / sum(uni.values())
    g = lambda key: np.asarray(rows[key], dtype=np.float64)
    seen2, seen3 = g("seen2"), g("seen3")
    c2, tot2 = g("c2"), g("tot2")
    n12, n22, n32 = g("n12"), g("n22"), g("n32")
    c3, tot3 = g("c3"), g("tot3")
    n13, n23, n33 = g("n13"), g("n23"), g("n33")
    n2 = n12 + n22 + n32
    n3 = n13 + n23 + n33

    def disc_kn(c, tot, n, base, d):
        return np.where(c > 0, np.maximum(c - d, 0.0) / tot + (d * n / tot) * base,
                        (d * n / tot) * base)

    def disc_mkn(c, tot, n1, n2_, n3_, base, d1, d2, d3):
        dc = np.where(c == 1, d1, np.where(c == 2, d2, np.where(c >= 3, d3, 0.0)))
        back = (d1 * n1 + d2 * n2_ + d3 * n3_) / tot
        return np.maximum(c - dc, 0.0) / tot + back * base

    out = {}
    out["unigram raw"] = nll(p1r)
    out["unigram cont"] = nll(p1c)
    # bigram only (D fitted) and trigram with a fixed D, continuation unigram
    for d in (0.5, 0.75, 0.86):
        pb = seen2 * disc_kn(c2, tot2, n2, p1c, d) + (1 - seen2) * p1c
        out["bigram KN D=%.2f" % d] = nll(pb)
        pt = seen3 * disc_kn(c3, tot3, n3, pb, d) + (1 - seen3) * pb
        out["trigram KN D=%.2f" % d] = nll(pt)
    # per-context Ney discount
    dn2 = np.where(n12 + 2 * n22 > 0, n12 / (n12 + 2 * n22), 0.75)
    dn3 = np.where(n13 + 2 * n23 > 0, n13 / (n13 + 2 * n23), 0.75)
    pb = seen2 * (np.maximum(c2 - dn2, 0) / tot2 + (dn2 * n2 / tot2) * p1c) + (1 - seen2) * p1c
    pt = seen3 * (np.maximum(c3 - dn3, 0) / tot3 + (dn3 * n3 / tot3) * pb) + (1 - seen3) * pb
    out["trigram per-context Ney"] = nll(pt)

    # modified KN: three discounts per order, coordinate descent
    def eval_mkn(p2d, p3d, base=p1c):
        bb = seen2 * disc_mkn(c2, tot2, n12, n22, n32, base, *p2d) + (1 - seen2) * base
        return (seen3 * disc_mkn(c3, tot3, n13, n23, n33, bb, *p3d) + (1 - seen3) * bb), bb

    p2d, p3d = [0.75, 0.75, 0.75], [0.75, 0.75, 0.75]
    best, _ = eval_mkn(p2d, p3d)
    for _round in range(3):
        for which in (2, 3):
            for j in range(3):
                vals = np.linspace(0.05, 0.95, 19)
                cur = p2d if which == 2 else p3d
                scores = []
                for v in vals:
                    trial = list(cur)
                    trial[j] = float(v)
                    pt, _ = eval_mkn(trial if which == 2 else p2d, p2d if which == 2 else trial)
                    scores.append(nll(pt))
                i = int(np.argmin(scores))
                cur[j] = float(vals[i])
    pt_best, bb_best = eval_mkn(p2d, p3d)
    out["trigram modified KN"] = nll(pt_best)
    print("modified KN discounts: bigram D1,D2,D3+", [round(x, 2) for x in p2d],
          "trigram", [round(x, 2) for x in p3d])
    # single fitted D by grid on dev (what fit_discounts does), both orders equal
    best_kn = (float("inf"), 0.75, 0.75)
    for d3 in np.linspace(0.05, 0.95, 19):
        pb = seen2 * disc_kn(c2, tot2, n2, p1c, d3) + (1 - seen2) * p1c
        pt = seen3 * disc_kn(c3, tot3, n3, pb, d3) + (1 - seen3) * pb
        v = nll(pt)
        if v < best_kn[0]:
            best_kn = (v, float(d3), float(d3))
    out["trigram KN fit (dev)"] = best_kn[0]
    print("fitted single D:", round(best_kn[1], 2))
    # and with the raw unigram as back-off instead of the continuation unigram
    pb = seen2 * disc_kn(c2, tot2, n2, p1r, 0.75) + (1 - seen2) * p1r
    pt = seen3 * disc_kn(c3, tot3, n3, pb, 0.75) + (1 - seen3) * pb
    out["trigram KN D=0.75, raw unigram backoff"] = nll(pt)
    for k_, v in out.items():
        print("%-42s dev ppl %8.2f" % (k_, math.exp(v)))


if __name__ == "__main__":
    main()
