"""The learned read-out on WikiText-103: perplexity, page reads, cache, loop, calibration.

The same blocks as tools/eval_lm_cross.py (shard 00: block A = the 2,000 sentences after
the 4M-token prefix, block B = 30,000 sentences later), scored by a .nn model trained on
the first 1M tokens.  Everything the count arm reports is reported here: ppl, nats per
token, reads per token (a sentence window = one forward pass), the cold and streaming
numbers, the cache sweep (the table of wc103_1m.loop against the model), the cycle
structure of f(w) = argmax p(. | w) and the calibration of the top-1 mass.

    python3 tools/eval_nn_lm.py --model data/wt103_1m_nn.nn

Writes eval/nn_lm.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from loopread.model import FileModel
from loopread.nn import NeuralModel, BOS, EOS, UNK
from loopread.readout import SPECIALS, _top
from loopread.text import split_sentences

DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")
PARQUET = os.path.join(DATA, "parquet")
ROWS = 120000
BLOCK = 2000
BLOCK_B_OFFSET = 30000
ARMS = (1_000_000, 2_000_000, 4_000_000)
BINS = [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.8), (0.8, 1.01)]


def stream(which="00"):
    import polars as pl
    p = os.path.join(PARQUET, "train-000%s-of-00002.parquet" % which)
    if not os.path.exists(p):
        p = os.path.join(PARQUET, "train-%s.parquet" % which)
    rows = pl.scan_parquet(p).head(ROWS).collect()["text"].to_list()
    return split_sentences("\n".join(rows))


def blocks_of(sents):
    counts = [len(s) + 1 for s in sents]
    cum = []
    c = 0
    for n in counts:
        c += n
        cum.append(c)

    def end_of(M):
        for i, v in enumerate(cum):
            if v >= M:
                return i + 1
        raise ValueError("stream too short")

    k4 = end_of(max(ARMS))
    out = {"A": {"start": k4, "end": k4 + BLOCK},
           "B": {"start": k4 + BLOCK_B_OFFSET, "end": k4 + BLOCK_B_OFFSET + BLOCK}}
    for name, rng in out.items():
        rng["sentences"] = sents[rng["start"]:rng["end"]]
        rng["tokens"] = sum(counts[rng["start"]:rng["end"]])
    return out, end_of(1_000_000)


def ppl_and_reads(m, sents):
    m.reset()
    nats, ntok = m.score_sentences(sents)
    return {"ppl": math.exp(nats / ntok), "nats_per_token": nats / ntok,
            "test_tokens": ntok, "reads_per_token": m.reads / ntok,
            "reads": m.reads}


def streaming(m, sents, max_tokens):
    """One read-out per token, context = the previous two words (the count arm's protocol)."""
    m.reset()
    nats, ntok = 0.0, 0
    for s in sents:
        ids = [BOS] + [UNK if m.word_id(t) is None else m.word_id(t) for t in s] + [EOS]
        for i in range(1, len(ids)):
            p = m.next_dist(tuple(ids[max(0, i - 2):i]))
            nats -= math.log(max(float(p[ids[i]]), 1e-12))
            ntok += 1
            if ntok >= max_tokens:
                return {"ppl": math.exp(nats / ntok), "reads_per_token": m.reads / ntok,
                        "tokens": ntok, "reads": m.reads}
    return {"ppl": math.exp(nats / ntok), "reads_per_token": m.reads / ntok,
            "tokens": ntok, "reads": m.reads}


def loop_structure(m):
    m.reset()
    f = {}
    special_top = 0
    for w in range(SPECIALS, m.vocab):
        p = m.next_dist((w,))
        if int(p.argmax()) < SPECIALS:
            special_top += 1
        keep = _top(p, 1)
        if keep:
            f[w] = keep[0][0]
    reads_per_step = m.reads / max(1, len(f))
    done, cycles = set(), []
    for start in f:
        if start in done:
            continue
        path, at, x = [], {}, start
        while x in f and x not in done and x not in at:
            at[x] = len(path)
            path.append(x)
            x = f[x]
        if x in at:
            cycles.append(path[at[x]:])
        done.update(path)
    root = {}
    for ci, cyc in enumerate(cycles):
        for y in cyc:
            root[y] = ci
    dist = {}
    for ci, cyc in enumerate(cycles):
        for y in cyc:
            dist[y] = 0
    for x in f:
        trail, y = [], x
        while y not in dist and y in f:
            trail.append(y)
            y = f[y]
        d0 = dist.get(y, 0)
        for z in reversed(trail):
            d0 += 1
            dist[z] = d0
            root[z] = root.get(y)
    basins = Counter(root[x] for x in f if root.get(x) is not None)
    lens = Counter(len(c) for c in cycles)
    top = []
    for ci, n in basins.most_common(8):
        cyc = cycles[ci]
        top.append({"basin": n, "cycle_length": len(cyc),
                    "cycle": [m.word(w) for w in cyc],
                    "basin_share": n / len(f)})
    return {"vocab": m.vocab, "map": "f(w) = argmax_y p(y | w), specials masked",
            "nodes": len(f), "cycles": len(cycles),
            "cycle_lengths": {str(k): v for k, v in sorted(lens.items())},
            "max_cycle": max(lens) if lens else 0,
            "max_transient": max(dist.values()) if dist else 0,
            "mean_transient": sum(dist.values()) / len(dist) if dist else 0.0,
            "largest_basins": top,
            "special_argmax_fraction": special_top / max(1, len(f)),
            "reads_per_step": reads_per_step}


def calibration(m, sents, max_tokens):
    m.reset()
    rows = []
    for s in sents:
        ids = [BOS] + [UNK if m.word_id(t) is None else m.word_id(t) for t in s] + [EOS]
        for i in range(1, len(ids)):
            p = m.next_dist(tuple(ids[max(0, i - 2):i]))
            top = int(p.argmax())
            rows.append((float(p[top]), 1.0 if top == ids[i] else 0.0))
            if len(rows) >= max_tokens:
                break
        if len(rows) >= max_tokens:
            break
    table = []
    for lo, hi in BINS:
        sub = [r for r in rows if lo <= r[0] < hi]
        table.append({"lo": lo, "hi": hi, "n": len(sub),
                      "conf": float(np.mean([r[0] for r in sub])) if sub else None,
                      "acc": float(np.mean([r[1] for r in sub])) if sub else None})
    n = len(rows)
    ece = float(sum(b["n"] * abs(b["acc"] - b["conf"]) for b in table if b["n"]) / n) if n else None
    return {"n": n, "acc": float(np.mean([r[1] for r in rows])) if rows else None,
            "conf": float(np.mean([r[0] for r in rows])) if rows else None,
            "ece": ece, "bins": table, "reads_per_token": m.reads / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(DATA, "wt103_1m_nn.nn"))
    ap.add_argument("--table", default=os.path.join(DATA, "wt103_1m.loop"))
    ap.add_argument("--out", default=os.path.join(EVAL, "nn_lm.json"))
    ap.add_argument("--stream-tokens", type=int, default=2000)
    ap.add_argument("--calib-tokens", type=int, default=3000)
    ap.add_argument("--loop", action="store_true", default=True)
    ap.add_argument("--slice-only", action="store_true",
                    help="only recompute the 2,000-token slice of block A")
    a = ap.parse_args()
    if a.slice_only:
        slice_only(a)
        return
    t0 = time.time()
    out = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            out = json.load(f)
    meta_path = a.model.replace(".nn", ".json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    sents = stream("00")
    blk, k1 = blocks_of(sents)
    m0 = NeuralModel(a.model, cache=256)
    out["model"] = {"file": os.path.basename(a.model), "config": m0.config,
                    "pages": m0.n_pages, "bytes": m0.n_pages * 4096,
                    "params": meta.get("config", {}).get("params"),
                    "load_reads": m0.load_reads,
                    "train_seconds": meta.get("seconds")}
    out["blocks"] = {}
    for name in ("A", "B"):
        r = ppl_and_reads(m0, blk[name]["sentences"])
        oov = sum(1 for s in blk[name]["sentences"] for t in s if m0.word_id(t) is None)
        r["oov_rate"] = oov / r["test_tokens"]
        out["blocks"][name] = r
        print("block %s: ppl %.2f, reads/token %.2f, %d tokens, %.0f s"
              % (name, r["ppl"], r["reads_per_token"], r["test_tokens"], time.time() - t0),
              flush=True)
    m_cold = NeuralModel(a.model, cache=0)
    out["cold_stream"] = streaming(m_cold, blk["A"]["sentences"], a.stream_tokens)
    m_warm = NeuralModel(a.model, cache=256)
    out["cached_stream"] = streaming(m_warm, blk["A"]["sentences"], a.stream_tokens)
    print("streaming (per token, cache 0): %.1f reads/token; cache 256: %.1f reads/token"
          % (out["cold_stream"]["reads_per_token"], out["cached_stream"]["reads_per_token"]),
          flush=True)
    part = blk["A"]["sentences"][:300]
    sweep = {"caches": [], "neural": [], "table": []}
    for c in (0, 64, 256, 512, 1024, 2048, 4096):
        mn = NeuralModel(a.model, cache=c)
        rn = ppl_and_reads(mn, part)
        mt = FileModel(a.table, cache=c)
        rt = ppl_and_reads(mt, part) if mt.smoothing else {}
        sweep["caches"].append(c)
        sweep["neural"].append({"reads_per_token": rn["reads_per_token"], "ppl": rn["ppl"]})
        sweep["table"].append({"reads_per_token": rt.get("reads_per_token"),
                               "ppl": rt.get("ppl")})
        print("cache %5d pages: model %.2f reads/token, table %.2f reads/token"
              % (c, rn["reads_per_token"], rt.get("reads_per_token", float("nan"))), flush=True)
    out["cache_sweep"] = sweep
    out["loop"] = loop_structure(m_cold)
    print("loop: %d cycles, max cycle %d, largest basin %.3f, reads/step %.0f"
          % (out["loop"]["cycles"], out["loop"]["max_cycle"],
             out["loop"]["largest_basins"][0]["basin_share"] if out["loop"]["largest_basins"] else 0,
             out["loop"]["reads_per_step"]), flush=True)
    out["calibration"] = calibration(m_cold, blk["A"]["sentences"], a.calib_tokens)
    print("calibration: n=%d acc %.3f conf %.3f ECE %.3f"
          % (out["calibration"]["n"], out["calibration"]["acc"] or 0,
             out["calibration"]["conf"] or 0, out["calibration"]["ece"] or 0), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.0f s)" % (a.out, time.time() - t0))


def slice_only(a):
    """The first ~2,000 tokens of block A, full-context scoring (the stream slice)."""
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    sents = stream("00")
    blk, k1 = blocks_of(sents)
    m = NeuralModel(a.model, cache=256)
    sub, n = [], 0
    for s in blk["A"]["sentences"]:
        sub.append(s)
        n += len(s) + 1
        if n >= a.stream_tokens:
            break
    m.reset()
    nats, ntok = m.score_sentences(sub)
    out["slice"] = {"tokens": ntok, "sentences": len(sub),
                    "ppl_full_context": math.exp(nats / ntok),
                    "reads": m.reads}
    meta_path = a.model.replace(".nn", ".json")
    if os.path.exists(meta_path):
        out.setdefault("model", {})["dev_ppl"] = json.load(open(meta_path)).get("dev_ppl")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("slice: %d tokens of block A, full-context ppl %.2f" % (ntok, math.exp(nats / ntok)))


if __name__ == "__main__":
    main()
