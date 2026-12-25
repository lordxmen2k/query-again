"""The language-model arm: build, score, generate, and count page reads.

Corpus: the WikiText-103 raw training text (Salesforce/wikitext, raw-v1, shard 00),
read from data/parquet/train-00.parquet and tokenised by loopread.text.  The tokenised
stream is cut into sentences; the training stream is the first M tokens for
M = 1, 2 and 4 million, and the test block is the 2,000 sentences that follow the
4M-token prefix, held out from every arm.  Within an arm a random 5% fold of
sentences (seed 0) fits the read-out's discounts and the tables are built from the
other 95%.

For the 1M arm the interpolated mixture of the first build is scored as an ablation,
with the unigram and bigram rows through the same read-out code.  The largest arm
also gets the breakdown of nats per back-off order and the generation samples.

Run:  python3 tools/eval_lm.py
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
os.makedirs(EVAL, exist_ok=True)

ARMS = (1_000_000, 2_000_000, 4_000_000)
VOCAB = 20000
ROWS = 120000


def _stream():
    """The tokenised sentences of the first ROWS rows of the raw training shard."""
    import polars as pl
    lf = pl.scan_parquet(os.path.join(DATA, "parquet", "train-00.parquet"))
    rows = lf.head(ROWS).collect()["text"].to_list()
    return split_sentences("\n".join(rows))


def main():
    t0 = time.time()
    sents = _stream()
    counts = [len(s) + 1 for s in sents]   # plus the end-of-sentence token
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

    kmax = end_of(max(ARMS))
    test = sents[kmax:kmax + 2000]
    test_tokens = sum(counts[kmax:kmax + 2000])
    print("prepared %d sentences, %d tokens; test block at %d (%d tokens), %.1f s"
          % (len(sents), cum[-1], kmax, test_tokens, time.time() - t0), flush=True)

    scaling = []
    paths = {}
    for M in ARMS:
        k = end_of(M)
        tag = "wt103_%dm" % (M // 1_000_000)
        arm_path = os.path.join(DATA, tag + ".txt")
        with open(arm_path, "w", encoding="utf-8") as f:
            for s in sents[:k]:
                f.write(" ".join(s) + " .\n")
        out = os.path.join(DATA, tag + ".loop")
        info = build(arm_path, out, vocab_size=VOCAB, dev_frac=0.05, seed=0)
        paths[M] = (arm_path, out, info)
        m = FileModel(out, cache=256)
        m.reset()
        nats, ntok = m.score_sentences(test)
        row = {"tokens": M, "train_sentences": k, "build": info,
               "ppl": math.exp(nats / ntok), "nats_per_token": nats / ntok,
               "test_tokens": ntok, "reads_per_token_cached": m.reads / ntok,
               "seconds": round(time.time() - t0, 1)}
        scaling.append(row)
        print("arm %d tokens: ppl %.2f, keys %d, bytes %d, reads/token %.2f (%.0f s)"
              % (M, row["ppl"], info["ctx_keys"], info["bytes"],
                 row["reads_per_token_cached"], time.time() - t0), flush=True)

    # the 1M arm's read-out ablation: mixture, interpolated bigram, unigram
    arm1, out1, info1 = paths[ARMS[0]]
    out_mix = os.path.join(DATA, "wt103_1m_interp.loop")
    info_mix = build(arm1, out_mix, vocab_size=VOCAB, dev_frac=0.05, seed=0,
                     smoothing="interp")
    mi = FileModel(out_mix, cache=256)
    mi.reset()
    nats_mix, ntok_mix = mi.score_sentences(test)
    ppl_mix = math.exp(nats_mix / ntok_mix)
    print("1M mixture scored (%.0f s)" % (time.time() - t0), flush=True)
    mi.l3, mi.l2 = 0.0, 0.0
    u_nats, _ = mi.score_sentences(test)
    mi.l3, mi.l2 = 0.0, 0.5
    b_nats, _ = mi.score_sentences(test)
    print("1M baselines scored (%.0f s)" % (time.time() - t0), flush=True)

    m1 = FileModel(out1, cache=256)
    oov = 0
    for s in test:
        for t in s:
            if m1.word_id(t) is None:
                oov += 1
    oov_rate = oov / test_tokens

    mc = FileModel(out1, cache=0)
    mc.reset()
    ntok0 = 0
    for s in test:
        if ntok0 >= 2000:
            break
        ids = [mc.word_id(t) for t in s]
        seq = [1] + [0 if i is None else i for i in ids] + [2]
        for i in range(1, len(seq)):
            mc.prob(seq[i], seq[max(0, i - 2):i])
            ntok0 += 1
    cold_reads = mc.reads / ntok0

    # the largest arm: where the nats go, and samples
    mL = FileModel(paths[ARMS[-1]][1], cache=256)
    mL.reset()
    br = mL.explain_sentences(test)
    tot_n = sum(v[0] for v in br.values())
    tot_nats = sum(v[1] for v in br.values())
    breakdown = {k: {"n": c, "share": c / tot_n, "nats_per_token": n / c,
                     "share_of_nats": n / tot_nats}
                 for k, (c, n) in sorted(br.items(), key=lambda kv: -kv[1][1])}

    gen = []
    for prompt in (["the"], ["in", "the"], ["the", "war"]):
        ids = mL.generate(prompt, n=40, seed=7, temperature=0.8, top_k=20)
        gen.append({"prompt": " ".join(prompt),
                    "text": " ".join((prompt + [mL.word(w) or "<unk>" for w in ids])[:40])})

    out = {
        "corpus": "WikiText-103 raw-v1 training shard 00 (Salesforce/wikitext), "
                  "tokenised by loopread.text; rows 0..%d" % ROWS,
        "protocol": {"vocab": VOCAB, "dev_frac": 0.05, "dev_seed": 0,
                     "test_sentences": 2000, "test_start_sentence": kmax,
                     "test_tokens": test_tokens,
                     "arms_tokens": list(ARMS)},
        "scaling": scaling,
        "ablation_1m": {"ppl_discounted": scaling[0]["ppl"],
                        "ppl_mixture": ppl_mix,
                        "ppl_bigram_interp": math.exp(b_nats / ntok_mix),
                        "ppl_unigram": math.exp(u_nats / ntok_mix),
                        "mixture_weights": info_mix["weights"],
                        "disc": info1["disc"],
                        "oov_rate": oov_rate},
        "test": {"reads_per_token_cached": scaling[0]["reads_per_token_cached"],
                 "reads_per_token_cold": cold_reads, "cache_pages": 256,
                 "ppl": scaling[0]["ppl"]},
        "breakdown_largest_arm": breakdown,
        "generation": gen,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(EVAL, "lm.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("test block: ppl %.2f; 1M ablation: mixture %.2f, bigram %.2f, unigram %.2f"
          % (scaling[0]["ppl"], ppl_mix, math.exp(b_nats / ntok_mix),
             math.exp(u_nats / ntok_mix)))
    print("reads/token cached %.2f, cold %.2f; oov %.4f"
          % (scaling[0]["reads_per_token_cached"], cold_reads, oov_rate))
    for k, v in breakdown.items():
        print("  %-16s n=%6d share=%5.1f%% nats/token=%6.3f nats_share=%5.1f%%"
              % (k, v["n"], 100 * v["share"], v["nats_per_token"], 100 * v["share_of_nats"]))
    for g in gen:
        print("gen[%s]: %s" % (g["prompt"], g["text"]))
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
