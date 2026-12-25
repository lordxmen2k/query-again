"""The language-model arm: build, score, generate, and count page reads.

The text (WikiText-103, first 1M words) is split by sentence: the first 90% is the
training text, of which a random 5% is held out to fit the two mixture weights; the
next 2,000 sentences are the test set and are never seen by the builder.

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
from loopread.text import read_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
DATA = os.path.join(ROOT, "data")
os.makedirs(EVAL, exist_ok=True)


def main():
    t0 = time.time()
    corpus = os.path.join(DATA, "wt103_1m.txt")
    sents = read_sentences(corpus)
    n = len(sents)
    cut = int(n * 0.90)
    train_sents = sents[:cut]
    test = sents[cut:cut + 2000]
    train_path = os.path.join(DATA, "wt103_train.txt")
    with open(train_path, "w", encoding="utf-8") as f:
        for s in train_sents:
            f.write(" ".join(s) + " .\n")
    out_path = os.path.join(DATA, "wt103_1m.loop")
    info = build(train_path, out_path, vocab_size=20000, dev_frac=0.05, seed=0)

    m = FileModel(out_path, cache=256)
    m.reset()
    nats, ntok = m.score_sentences(test)
    warm_reads = m.reads / ntok
    ppl = math.exp(nats / ntok)

    # cold reads: a pager with no cache on the first 2,000 scored tokens
    mc = FileModel(out_path, cache=0)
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

    # baselines through the same read-out code
    ref = FileModel(out_path)
    ref.l3, ref.l2 = 0.0, 0.0
    u_nats, _ = ref.score_sentences(test)
    ref.l3, ref.l2 = 0.0, 0.5
    b_nats, _ = ref.score_sentences(test)

    gen = []
    for prompt in (["the"], ["in", "the"], ["the", "war"]):
        ids = m.generate(prompt, n=30, seed=7, temperature=0.8, top_k=20)
        gen.append({"prompt": " ".join(prompt),
                    "text": " ".join((prompt + [m.word(w) or "<unk>" for w in ids])[:40])})
    out = {
        "split": {"sentences": n, "train": len(train_sents), "test": len(test),
                  "test_tokens": ntok, "dev_frac": 0.05, "seed": 0},
        "build": info,
        "test": {"nats_per_token": nats / ntok, "ppl": ppl,
                 "ppl_unigram": math.exp(u_nats / ntok),
                 "ppl_bigram_interp": math.exp(b_nats / ntok),
                 "reads_per_token_cached": warm_reads,
                 "reads_per_token_cold": cold_reads, "cache_pages": 256},
        "generation": gen,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(EVAL, "lm.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("build", {k: info[k] for k in ("vocab", "tokens", "ctx_keys", "bytes", "weights")})
    print("test", out["test"])
    for g in gen:
        print("gen[%s]: %s" % (g["prompt"], g["text"]))
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
