"""World experiments: composition, the exchange rate, calibration, and what a miss returns.

Writes eval/world.json.  Seeds are fixed here and recorded in the json.
Run:  python3 tools/eval_world.py
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel, build
from loopread.readout import loop, loop_controlled, mass_gold, recall_gold
from loopread.world import corpus_text, make_queries, make_world, reach

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
DATA = os.path.join(ROOT, "data")
os.makedirs(EVAL, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

SEEDS = {"world": 0, "corpus": 1, "queries": 2, "materialised_queries": 3, "calibration": 5}


def _build(text, tag, vocab=2000, dev_frac=0.0):
    path = os.path.join(DATA, tag + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    out = os.path.join(DATA, tag + ".loop")
    info = build(path, out, vocab_size=vocab, dev_frac=dev_frac)
    return out, info


def _agg(rows, key):
    if not rows:
        return float("nan")
    return float(np.mean([r[key] for r in rows]))


def _one(model, q, beam):
    """Run one query; a word missing from the vocabulary is an unanswered query.

    reads is what the query costs from its arrival as words to its answer as a word:
    the dictionary lookup of the start word and of each relation word, the hops, and
    the inverse lookup of the answer word.  Checking against the gold set is
    evaluation, not query, and is not counted.  hop_reads is the hops alone.
    """
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return {"hops": q["hops"], "unknown": 1.0, "recall": 0.0, "mass": 0.0,
                "reads": model.reads, "hop_reads": 0, "support": 0, "conf": 0.0,
                "top_in_gold": 0.0}
    r0 = model.reads
    st = loop(model, start, rels, beam=beam)
    hop_reads = model.reads - r0
    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
    word = model.word(top[0]) if top[0] is not None else None
    reads = model.reads
    return {"hops": q["hops"], "unknown": 0.0, "recall": recall_gold(model, st, q["gold"]),
            "mass": mass_gold(model, st, q["gold"]), "reads": reads,
            "hop_reads": hop_reads, "support": len(st), "conf": top[1],
            "top_in_gold": float(word in q["gold"])}


def experiment_composition(world, queries, obs, tag):
    text, nf = corpus_text(world, obs=obs, seed=SEEDS["corpus"])
    path, info = _build(text, tag)
    m = FileModel(path)
    out = {"obs": obs, "facts": nf, "model": info, "beam": {}}
    for beam in (1, 2, 4):
        rows = [_one(m, q, beam) for q in queries]
        per = {}
        for h in sorted(set(q["hops"] for q in queries)):
            sub = [r for r in rows if r["hops"] == h]
            per[h] = {"n": len(sub), "recall": _agg(sub, "recall"), "mass": _agg(sub, "mass"),
                      "reads": _agg(sub, "reads"), "hop_reads": _agg(sub, "hop_reads"),
                      "support": _agg(sub, "support"),
                      "conf": _agg(sub, "conf"), "top_in_gold": _agg(sub, "top_in_gold"),
                      "unknown": _agg(sub, "unknown")}
        out["beam"][beam] = per
    return out


def experiment_controller(world, queries, tag):
    """The read-out controller: a confidence gate on the beam, and a stop on the prior.

    The gate keeps the runner-up only when its probability is at least rho times the
    top word's: rho = 0 is the fixed beam 2, rho > 1 the fixed beam 1.  With stop, a
    hop whose top word is a relation word ends the loop (the read-out fell back to
    the prior: the path is broken).
    """
    m = FileModel(os.path.join(DATA, tag + ".loop"))
    rel_ids = {m.word_id(r) for r in world["relations"]}
    out = {"policy": {}, "n": len(queries)}
    for rho in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        for stop in (False, True):
            key = "rho=%.2f%s" % (rho, "+stop" if stop else "")
            per = {}
            for h in (1, 2, 3):
                sub = []
                for q in queries:
                    if q["hops"] != h:
                        continue
                    m.reset()
                    start = m.word_id(q["start"])
                    rels = [m.word_id(r) for r in q["rels"]]
                    if start is None or any(r is None for r in rels):
                        sub.append({"recall": 0.0, "reads": m.reads, "hop_reads": 0,
                                    "hops": 0.0, "top_in_gold": 0.0, "support": 0})
                        continue
                    r0 = m.reads
                    st, hops = loop_controlled(m, start, rels, rho=rho, wide=2,
                                               stop_on=(rel_ids if stop else None))
                    hop_reads = m.reads - r0
                    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
                    word = m.word(top[0]) if top[0] is not None else None
                    reads = m.reads
                    sub.append({"recall": recall_gold(m, st, q["gold"]), "reads": reads,
                                "hop_reads": hop_reads, "hops": float(hops),
                                "support": len(st), "top_in_gold": float(word in q["gold"])})
                per[h] = {"n": len(sub), "recall": _agg(sub, "recall"),
                          "reads": _agg(sub, "reads"), "hops": _agg(sub, "hops"),
                          "top_in_gold": _agg(sub, "top_in_gold"),
                          "support": _agg(sub, "support")}
            out["policy"][key] = per
    return out

def _composed_text(world, seqs, seed):
    rows = []
    for seq in seqs:
        comp = "".join(seq)
        for x in world["entities"]:
            for z in sorted(reach(world, x, seq)):
                rows.append("%s %s %s ." % (x, comp, z))
    random.Random(seed).shuffle(rows)
    return "".join(r + "\n" for r in rows)


def experiment_materialised(world, base_info):
    import itertools
    R = world["relations"]
    out = {"base": {k: base_info[k] for k in ("vocab", "tokens", "ctx_keys", "bytes", "pages")},
           "rows": []}
    base = FileModel(os.path.join(DATA, "world_obs100.loop"))
    for h in (1, 2, 3):
        seqs = [list(t) for t in itertools.product(R, repeat=h)]
        text = _composed_text(world, seqs, seed=h)
        path, info = _build(text, "world_comp%d" % h)
        m = FileModel(path)
        qs = make_queries(world, 60, (h,), seed=SEEDS["materialised_queries"] + h)
        loop_rows, comp_rows = [], []
        for q in qs:
            loop_rows.append(_one(base, q, beam=4))
            qc = {"hops": h, "start": q["start"], "rels": ["".join(q["rels"])], "gold": q["gold"]}
            comp_rows.append(_one(m, qc, beam=2 ** h))
        out["rows"].append({
            "hops": h, "n": len(qs),
            "loop_reads": _agg(loop_rows, "reads"), "loop_recall": _agg(loop_rows, "recall"),
            "comp_reads": _agg(comp_rows, "reads"), "comp_recall": _agg(comp_rows, "recall"),
            "comp_beam": 2 ** h,
            "comp": {k: info[k] for k in ("vocab", "tokens", "ctx_keys", "bytes", "pages")},
            "key_ratio": info["ctx_keys"] / base_info["ctx_keys"],
            "byte_ratio": info["bytes"] / base_info["bytes"],
        })
    return out


def experiment_calibration(world, obs=0.5):
    text, _ = corpus_text(world, obs=obs, seed=SEEDS["corpus"])
    path, info = _build(text, "world_obs50")
    m = FileModel(path)
    qs = make_queries(world, 150, (2,), seed=SEEDS["calibration"])
    rows = [_one(m, q, beam=2) for q in qs]
    bins = [(0.0, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.01)]
    table = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r["conf"] < hi]
        table.append({"lo": lo, "hi": hi, "n": len(sub), "conf": _agg(sub, "conf"),
                      "acc": _agg(sub, "top_in_gold")})
    return {"obs": obs, "n": len(rows), "acc": _agg(rows, "top_in_gold"),
            "conf": _agg(rows, "conf"), "bins": table}


def experiment_misses(world, obs=0.8):
    """What a missing key returns, and how often a key is missing."""
    path = os.path.join(DATA, "world_obs80.loop")
    m = FileModel(path)
    # facts whose (x, r) context is absent from the table
    miss = [(x, r) for x in world["entities"] for r in world["relations"]
            if m.succ(m.word_id(x), m.word_id(r)) is None]
    from collections import Counter
    tops = Counter()
    for x, r in miss:
        st = loop(m, m.word_id(x), [m.word_id(r)], beam=1)
        tops[m.word(max(st, key=st.get))] += 1
    return {"n_contexts": len(world["entities"]) * len(world["relations"]),
            "n_missing": len(miss), "top1": tops.most_common(8)}


def experiment_more_corpus(world, queries):
    """On two-hop queries: one read at 0.4 / 0.7 / 1.0 of the world, and the loop."""
    extra = []
    for obs in (0.4, 0.7):
        text, nf = corpus_text(world, obs=obs, seed=SEEDS["corpus"] + int(obs * 100))
        path, info = _build(text, "world_obs%d" % int(obs * 100))
        m = FileModel(path)
        q2 = [q for q in queries if q["hops"] == 2]
        one = [_one(m, {"hops": 2, "start": q["start"], "rels": q["rels"][:1], "gold": q["gold"]}, beam=2)
               for q in q2]
        two = [_one(m, q, beam=2) for q in q2]
        extra.append({"obs": obs, "facts": nf, "bytes": info["bytes"],
                      "one_hop_recall": _agg(one, "recall"), "loop_recall": _agg(two, "recall"),
                      "loop_reads": _agg(two, "reads")})
    return extra


def main():
    t0 = time.time()
    world = make_world(200, 4, 2, seed=SEEDS["world"])
    queries = make_queries(world, 180, (1, 2, 3), seed=SEEDS["queries"])
    comp100 = experiment_composition(world, queries, 1.0, "world_obs100")
    comp80 = experiment_composition(world, queries, 0.8, "world_obs80")
    out = {
        "seeds": SEEDS,
        "world": {"entities": 200, "relations": 4, "degree": 2, "facts": 1600},
        "composition": {"1.0": comp100, "0.8": comp80},
        "materialised": experiment_materialised(world, comp100["model"]),
        "calibration": experiment_calibration(world),
        "misses": experiment_misses(world),
        "more_corpus": experiment_more_corpus(world, queries),
        "controller": {"1.0": experiment_controller(world, queries, "world_obs100"),
                       "0.8": experiment_controller(world, queries, "world_obs80"),
                       "0.5": experiment_controller(world, queries, "world_obs50")},
    }
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(EVAL, "world.json"), "w") as f:
        json.dump(out, f, indent=1)
    # readable summary
    print("COMPOSITION  (recall, reads/query, confidence)  obs=1.0 then 0.8")
    for key in ("1.0", "0.8"):
        c = out["composition"][key]
        print(" obs", key, "model", {k: c["model"][k] for k in ("vocab", "tokens", "ctx_keys", "bytes")})
        for beam, per in c["beam"].items():
            print("   beam", beam, {h: (round(v["recall"], 3), round(v["reads"], 1), round(v["conf"], 3))
                                   for h, v in per.items()})
    print("MATERIALISED  base", out["materialised"]["base"])
    for r in out["materialised"]["rows"]:
        print("  h", r["hops"], "loop", round(r["loop_reads"], 1), "reads recall", round(r["loop_recall"], 3),
              "| one read of composed table", round(r["comp_reads"], 1), "reads recall",
              round(r["comp_recall"], 3), "beam", r["comp_beam"],
              "| keys x%.1f bytes x%.1f" % (r["key_ratio"], r["byte_ratio"]),
              "| comp ctx_keys", r["comp"]["ctx_keys"], "bytes", r["comp"]["bytes"])
    c = out["calibration"]
    print("CALIBRATION h=2 obs=0.5: acc %.3f conf %.3f" % (c["acc"], c["conf"]))
    for b in c["bins"]:
        print("   conf [%.2f,%.2f) n=%d conf %.3f acc %.3f" % (b["lo"], b["hi"], b["n"], b["conf"], b["acc"]))
    mm = out["misses"]
    print("MISSES: %d of %d contexts absent; top-1 answers %s" % (mm["n_missing"], mm["n_contexts"], mm["top1"][:5]))
    print("MORE CORPUS:", [(r["obs"], round(r["facts"]), round(r["bytes"]), round(r["one_hop_recall"], 3), round(r["loop_recall"], 3)) for r in out["more_corpus"]])
    print("CONTROLLER  (recall, reads, hops) for h=1,2,3; rho=0 is beam 2, rho>1 is beam 1")
    for key in ("1.0", "0.8", "0.5"):
        print(" obs", key)
        for pol, per in out["controller"][key]["policy"].items():
            print("   %-14s" % pol, {h: (round(v["recall"], 3), round(v["reads"], 1), round(v["hops"], 2)) for h, v in per.items()})
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
