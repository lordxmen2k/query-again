"""FB15k-237 read as a looped table: composition, price and gate on a real KG.

The worlds of tools/eval_seeds.py are synthetic relational graphs with a fixed
degree.  FB15k-237 is a real one: 310,116 triples over 14,541 entities and 237
relations, heavy-tailed (out-degree mean 21.3, max 1,518).  The file is built from a
seeded fraction obs of the triples exactly as a world is: tokens are e<id> r<id>
e<id> ., the gold answer of a query (x0, r1..rh) is what the *full* graph reaches.

Queries are sampled as random walks in the full graph: pick a start entity, follow
h edges uniformly, and keep (start, relation chain) --- the gold is the whole
reachable set under that chain.  Every beam, gate and read is the same code as for
the worlds (loopread.readout, loopread.model.FileModel, cache=0).

    python3 tools/eval_kg.py --nq 300 --obs 1.0,0.8,0.5

Writes eval/kg.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from loopread.model import FileModel, build
from loopread.readout import loop, loop_controlled, recall_gold
from loopread import kg as kgmod

DATA = os.path.join(ROOT, "data")
KG = os.path.join(DATA, "fb15k237")
EVAL = os.path.join(ROOT, "eval")
BEAMS = (1, 2, 4)
RHOS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
QSEED = 7


def corpus_for(triples, obs, seed, tag):
    txt = os.path.join(DATA, tag + ".txt")
    out = os.path.join(DATA, tag + ".loop")
    if not os.path.exists(out):
        text = kgmod.corpus_text(triples, obs=obs, seed=seed)
        with open(txt, "w", encoding="utf-8") as f:
            f.write(text)
        info = build(txt, out, vocab_size=20000, dev_frac=0.0)
        print("built %s: %d keys, %.1f MB, %d pages"
              % (tag, info["ctx_keys"], info["bytes"] / 1e6, info["pages"]), flush=True)
    return txt, out


def reach_set(adj, start, rels):
    return kgmod.reach(adj, start, rels)


def one(model, q, beam):
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return {"hops": q["hops"], "unknown": 1.0, "recall": 0.0, "top_in_gold": 0.0,
                "reads": model.reads, "hop_reads": 0, "conf": 0.0}
    r0 = model.reads
    st = loop(model, start, rels, beam=beam)
    hop_reads = model.reads - r0
    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
    word = model.word(top[0]) if top[0] is not None else None
    reads = model.reads
    top_in_gold = float(word in q["gold"])
    recall = recall_gold(model, st, q["gold"])
    return {"hops": q["hops"], "unknown": 0.0, "recall": recall,
            "top_in_gold": top_in_gold, "reads": reads, "hop_reads": hop_reads,
            "conf": float(top[1])}


def controlled(model, q, rel_ids, rho, stop):
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return {"hops": q["hops"], "recall": 0.0, "top_in_gold": 0.0, "reads": model.reads,
                "hop_reads": 0.0, "done": 0.0}
    r0 = model.reads
    st, done = loop_controlled(model, start, rels, rho=rho, wide=2,
                               stop_on=(rel_ids if stop else None))
    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
    word = model.word(top[0]) if top[0] is not None else None
    reads = model.reads
    return {"hops": q["hops"], "recall": recall_gold(model, st, q["gold"]),
            "top_in_gold": float(word in q["gold"]), "reads": reads,
            "hop_reads": reads - r0, "done": float(done)}


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "ci95": [m, m], "sd": 0.0, "n": n}
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": m, "ci95": [m - h, m + h], "sd": float(v.std(ddof=1)), "n": n}


def gold_stats(queries):
    """How big the gold sets are, and the ceiling a beam of b can reach per hop.

    The support of a beam-b state after h hops holds at most b^h words, so
    recall <= min(1, b^h / |gold|): on a multi-valued graph the beam, not the
    read-out, is the ceiling.
    """
    by_hop = {}
    for hop in (1, 2, 3):
        sizes = [len(q["gold"]) for q in queries if q["hops"] == hop]
        if not sizes:
            continue
        ent = {"n": len(sizes), "mean": float(np.mean(sizes)),
               "median": float(np.median(sizes)),
               "p90": float(np.percentile(sizes, 90)),
               "max": int(np.max(sizes)), "ceil": {}}
        for b in (1, 2, 4):
            ent["ceil"][str(b)] = float(np.mean(
                [min(1.0, (b ** hop) / float(s)) for s in sizes]))
        by_hop[str(hop)] = ent
    return by_hop


def price(triples, queries, top_chains=12):
    """What a materialised closure would cost for the chains the queries use.

    One-hop table: distinct (head, relation) keys and rows (= triples).  Composed
    table for a chain: distinct (head, chain) keys and rows (head, chain, tail) over
    the *full* graph, for the chains that appear most often in the query benchmark.
    """
    R = defaultdict(lambda: defaultdict(list))
    for h, r, t in triples:
        R[r][h].append(t)
    base_keys = len({(h, r) for h, r, t in triples})
    base_rows = len(triples)
    out = {"base_keys": base_keys, "base_rows": base_rows, "chains": {}, "by_hop": {}}
    for hop in (2, 3):
        chains = Counter(tuple(q["rels"]) for q in queries if q["hops"] == hop)
        chosen = [c for c, _ in chains.most_common(top_chains)]
        tot = {"keys": 0, "rows": 0, "chains": len(chosen)}
        detail = []
        for chain in chosen:
            keys = rows = 0
            rels = [int(c[1:]) for c in chain]
            first = R[rels[0]]
            for x, mids in first.items():
                zs = set(mids)
                for r in rels[1:]:
                    nxt = set()
                    for m in zs:
                        nxt.update(R[r].get(m, ()))
                    zs = nxt
                    if not zs:
                        break
                if zs:
                    keys += 1
                    rows += len(zs)
            tot["keys"] += keys
            tot["rows"] += rows
            detail.append({"chain": list(chain), "keys": keys, "rows": rows,
                           "n_queries": chains[chain]})
        out["by_hop"][str(hop)] = {
            "distinct_chains_in_queries": len(chains), "top_chains": detail,
            "keys": tot["keys"], "rows": tot["rows"],
            "key_ratio_vs_base": tot["keys"] / base_keys,
            "row_ratio_vs_base": tot["rows"] / base_rows}
    # the full two-hop closure, counted exactly, as the analytic upper bound
    ind = Counter(t for h, r, t in triples)
    outd = Counter(h for h, r, t in triples)
    out["full_two_hop_paths"] = int(sum(ind[m] * outd[m] for m in ind))
    return out


def miss_prior(model, queries, rel_tokens, n=400):
    """On contexts the corpus never stated: what does the read-out return?"""
    model.reset()
    asked = miss = prior = 0
    rel_ids = {model.word_id(r) for r in rel_tokens}
    for q in queries:
        if q["hops"] != 1:
            continue
        a = model.word_id(q["start"])
        r = model.word_id(q["rels"][0])
        if a is None or r is None:
            continue
        asked += 1
        if model.succ(a, r) is None:
            miss += 1
            p = model.next_dist((a, r))
            p[:3] = 0.0
            if p.sum() > 0 and int(p.argmax()) in rel_ids:
                prior += 1
        if asked >= n:
            break
    return {"asked": asked, "missing_contexts": miss,
            "top_is_relation_word": prior,
            "fraction_missing": miss / asked if asked else None,
            "fraction_prior_on_miss": (prior / miss) if miss else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nq", type=int, default=300)
    ap.add_argument("--obs", default="1.0,0.8,0.5")
    ap.add_argument("--hops", default="1,2,3")
    ap.add_argument("--top-chains", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(EVAL, "kg.json"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    obs_list = [float(x) for x in a.obs.split(",")]
    hops = [int(x) for x in a.hops.split(",")]
    n_ent, n_rel, triples = kgmod.load_fb15k()
    print("FB15k-237: %d entities, %d relations, %d triples (%.0f s)"
          % (n_ent, n_rel, len(triples), time.time() - t0), flush=True)
    queries = kgmod.sample_path_queries(triples, a.nq, hops=tuple(hops), seed=QSEED)
    byhop = Counter(q["hops"] for q in queries)
    print("queries:", dict(byhop), flush=True)
    rel_tokens = ["r%d" % i for i in range(n_rel)]

    out = {"config": {"dataset": "FB15k-237", "entities": n_ent, "relations": n_rel,
                      "triples": len(triples), "nq_per_hop": a.nq, "hops": hops,
                      "qseed": QSEED, "beams": list(BEAMS), "rhos": list(RHOS),
                      "query_hops": dict(byhop),
                      "degree": {"mean": len(triples) / n_ent,
                                 "max_out": max(Counter(h for h, r, t in triples).values()),
                                 "max_in": max(Counter(t for h, r, t in triples).values())}},
           "price": price(triples, queries, top_chains=a.top_chains),
           "gold": gold_stats(queries),
           "obs": {}}
    prev = {}
    if os.path.exists(a.out) and not a.force:
        try:
            prev = json.load(open(a.out)).get("obs", {})
        except Exception:  # noqa: BLE001
            prev = {}
    for obs in obs_list:
        if str(obs) in prev and not a.force:
            out["obs"][str(obs)] = prev[str(obs)]
            print("kept obs %.1f from %s" % (obs, a.out), flush=True)
            continue
        tag = "kg_obs%d" % int(round(obs * 100))
        _, path = corpus_for(triples, obs, seed=11, tag=tag)
        m = FileModel(path)
        rel_ids = {w for w in (m.word_id(r) for r in rel_tokens) if w is not None}
        kept = [q for q in queries
                if m.word_id(q["start"]) is not None
                and all(m.word_id(r) is not None for r in q["rels"])]
        res = {"path": os.path.basename(path), "composition": {}, "controller": {},
               "calibration": {}, "queries_used": len(kept),
               "queries_dropped_unknown": len(queries) - len(kept)}
        for beam in BEAMS:
            rows = [one(m, q, beam) for q in kept]
            res["composition"][str(beam)] = {}
            for h in hops + ["pooled"]:
                sub = rows if h == "pooled" else [r for r in rows if r["hops"] == h]
                res["composition"][str(beam)][str(h)] = {
                    k: float(np.mean([r[k] for r in sub]))
                    for k in ("recall", "reads", "hop_reads", "top_in_gold", "conf")}
                res["composition"][str(beam)][str(h)]["n"] = len(sub)
            if beam == 2:
                # calibration rows for the multi-hop queries: top-1 mass against hit
                for h in hops:
                    sub = [r for r in rows if r["hops"] == h]
                    res["calibration"][str(h)] = {
                        "n": len(sub), "acc": float(np.mean([r["top_in_gold"] for r in sub])),
                        "conf": float(np.mean([r["conf"] for r in sub]))}
        for rho in RHOS:
            for stop in (False, True):
                rows = [controlled(m, q, rel_ids, rho, stop) for q in kept]
                key = "rho=%.2f%s" % (rho, "+stop" if stop else "")
                res["controller"][key] = {}
                for h in hops + ["pooled"]:
                    sub = rows if h == "pooled" else [r for r in rows if r["hops"] == h]
                    res["controller"][key][str(h)] = {
                        k: float(np.mean([r[k] for r in sub]))
                        for k in ("recall", "reads", "hop_reads", "top_in_gold", "done")}
        res["miss_prior"] = miss_prior(m, kept, rel_tokens)
        out["obs"][str(obs)] = res
        print("obs %.1f: beam2 pooled recall %.3f reads %.1f; miss prior %.3f of %.3f missing"
              % (obs, res["composition"]["2"]["pooled"]["recall"],
                 res["composition"]["2"]["pooled"]["reads"],
                 res["miss_prior"]["fraction_prior_on_miss"] or 0.0,
                 res["miss_prior"]["fraction_missing"] or 0.0), flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.0f s)" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
