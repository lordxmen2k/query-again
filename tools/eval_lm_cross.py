"""Held-out blocks and a second shard for the language-model arm.

tools/eval_lm.py reported one test block of one shard: the 2,000 sentences that follow
the 4M-token prefix of WikiText-103 raw-v1 shard 00.  This script asks whether the
ordering of the read-outs and the size trend survive

  * a second held-out block of the same shard, 30,000 sentences later (block B), and
  * the whole experiment again on shard 01, an independent half of the same corpus
    with its own first 4M tokens as training and its own held-out block (block A/B).

usage:  python3 tools/eval_lm_cross.py 00
        python3 tools/eval_lm_cross.py 01
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel, build
from loopread.text import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
DATA = os.path.join(ROOT, "data")
PARQUET = os.path.join(DATA, "parquet")
os.makedirs(EVAL, exist_ok=True)

ARMS = (1_000_000, 2_000_000, 4_000_000)
VOCAB = 20000
ROWS = 120000
BLOCK = 2000
BLOCK_B_OFFSET = 30000
TAGS = {"00": "wt103", "01": "wt103s1"}


def _parquet(which):
    a = os.path.join(PARQUET, "train-000%s-of-00002.parquet" % which)
    b = os.path.join(PARQUET, "train-%s.parquet" % which)
    for p in (a, b):
        if os.path.exists(p):
            return p
    raise SystemExit("shard %s not found in %s (run tools/fetch_parquet.py %s)"
                     % (which, PARQUET, which))


def _stream(which):
    import polars as pl
    p = _parquet(which)
    rows = pl.scan_parquet(p).head(ROWS).collect()["text"].to_list()
    return split_sentences("\n".join(rows)), p


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "00"
    tag = TAGS[which]
    t0 = time.time()
    sents, pq = _stream(which)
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
        raise ValueError("stream too short for %d" % M)

    k4 = end_of(max(ARMS))
    blocks = {
        "A": {"start": k4, "end": k4 + BLOCK},
        "B": {"start": k4 + BLOCK_B_OFFSET, "end": k4 + BLOCK_B_OFFSET + BLOCK},
    }
    test = {}
    for name, rng in blocks.items():
        seg = sents[rng["start"]:rng["end"]]
        if len(seg) < BLOCK:
            raise SystemExit("block %s runs past the stream (%d < %d)" % (name, len(seg), BLOCK))
        test[name] = seg
        rng["tokens"] = sum(counts[rng["start"]:rng["end"]])
    print("shard %s: %d sentences, %d tokens; blocks %s, %.0f s"
          % (which, len(sents), cum[-1],
             {k: (v["start"], v["tokens"]) for k, v in blocks.items()}, time.time() - t0),
          flush=True)

    out_path = os.path.join(EVAL, "lm_cross.json")
    out = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            out = json.load(f)
    res = {"shard": which, "parquet": os.path.basename(pq), "stream_sentences": len(sents),
           "stream_tokens": cum[-1], "blocks": blocks, "arms": []}

    def arm_files(M):
        stem = "%s_%dm" % (tag, M // 1_000_000)
        return os.path.join(DATA, stem + ".txt"), os.path.join(DATA, stem + ".loop")

    for M in ARMS:
        k = end_of(M)
        txt, loop_path = arm_files(M)
        if not os.path.exists(loop_path):
            with open(txt, "w", encoding="utf-8") as f:
                for s in sents[:k]:
                    f.write(" ".join(s) + " .\n")
            info = build(txt, loop_path, vocab_size=VOCAB, dev_frac=0.05, seed=0)
            print("  built %s (%d tokens, %.0f s)" % (os.path.basename(loop_path), M,
                                                      time.time() - t0), flush=True)
        else:
            txts = open(txt, "r", encoding="utf-8").read() if os.path.exists(txt) else ""
            if txts and txts.split(" ", 2)[:2] != "".split():
                pass
        m = FileModel(loop_path, cache=256)
        info_h = m.header if hasattr(m, "header") else {}
        row = {"tokens": M, "train_sentences": k, "test": {}}
        for name in ("A", "B"):
            m.reset()
            nats, ntok = m.score_sentences(test[name])
            oov = 0
            for s in test[name]:
                for t in s:
                    if m.word_id(t) is None:
                        oov += 1
            row["test"][name] = {"ppl": math.exp(nats / ntok), "nats_per_token": nats / ntok,
                                 "test_tokens": ntok,
                                 "reads_per_token_cached": m.reads / ntok,
                                 "oov_rate": oov / ntok}
        row["build"] = {k: info_h.get(k) for k in ("vocab", "tokens", "ctx_keys", "bytes",
                                                   "pages", "disc")} if info_h else {}
        res["arms"].append(row)
        print("  arm %d: ppl A %.2f (%.0f s)" % (M, row["test"]["A"]["ppl"], time.time() - t0),
              flush=True)

    # cold reads for the largest arm on block A: the first 2,000 tokens, cache off
    ml = arm_files(max(ARMS))[1]
    mc = FileModel(ml, cache=0)
    mc.reset()
    ntok0 = 0
    for s in test["A"]:
        if ntok0 >= 2000:
            break
        ids = [mc.word_id(t) for t in s]
        seq = [1] + [0 if i is None else i for i in ids] + [2]
        for i in range(1, len(seq)):
            mc.prob(seq[i], seq[max(0, i - 2):i])
            ntok0 += 1
    res["cold_reads_per_token_4m_A"] = mc.reads / ntok0
    res["seconds"] = round(time.time() - t0, 1)
    out["shard_" + which] = res
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    for row in res["arms"]:
        print("%s %4dM: ppl A %.2f B %.2f | reads/tok A %.2f B %.2f | oov A %.3f"
              % (tag, row["tokens"] // 1_000_000, row["test"]["A"]["ppl"],
                 row["test"]["B"]["ppl"], row["test"]["A"]["reads_per_token_cached"],
                 row["test"]["B"]["reads_per_token_cached"], row["test"]["A"]["oov_rate"]))
    print("cold reads/token (4M, block A): %.2f; seconds %.0f"
          % (res["cold_reads_per_token_4m_A"], res["seconds"]))


if __name__ == "__main__":
    main()
