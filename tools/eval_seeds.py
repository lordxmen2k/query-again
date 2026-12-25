"""Replication sweep for the world experiments: seeds, degrees, intervals, held-out policy.

tools/eval_world.py ran each experiment once, on one world.  This script asks whether
the numbers survive new worlds, new corpora, a degree-3 graph, and whether a controller
threshold chosen on one half of the worlds still pays on the other half.

Worlds: 10 seeds x degrees {2, 3}; each world is a 200-entity, 4-relation graph and the
corpus states a fraction obs of its facts.  Seeds 101..105 choose the threshold, seeds
106..110 are held out.  Queries: 120 per world at hops 1, 2, 3 (independent of the world).

Output: eval/seeds.json.   Run:  python3 tools/eval_seeds.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel, build
from loopread.readout import loop, loop_controlled, recall_gold
from loopread.world import corpus_text, make_queries, make_world, reach

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")
os.makedirs(DATA, exist_ok=True)
os.makedirs(EVAL, exist_ok=True)

SEEDS = list(range(101, 111))
TUNE = SEEDS[:5]
HELDOUT = SEEDS[5:]
DEGREES = (2, 3)
OBS = (1.0, 0.8, 0.5)
BEAMS = (1, 2, 4)
NQ = 120
RHOS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
ENTITIES, RELS = 200, 4


def _build(text, tag):
    path = os.path.join(DATA, tag + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    out = os.path.join(DATA, tag + ".loop")
    return out, build(path, out, vocab_size=2000, dev_frac=0.0)


def _one(model, q, beam):
    """Same accounting as tools/eval_world.py: reads run from the words of the query
    to the word of the answer, checking the gold set is not charged."""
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
    reads = model.reads        # captured before the gold set is checked: that check
    top_in_gold = float(word in q["gold"])   # is evaluation, not query (Section 2.4)
    recall = recall_gold(model, st, q["gold"])
    return {"hops": q["hops"], "unknown": 0.0, "recall": recall,
            "top_in_gold": top_in_gold, "reads": reads,
            "hop_reads": hop_reads, "conf": top[1]}


def _controlled(model, q, rel_ids, rho, stop):
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return {"hops": q["hops"], "recall": 0.0, "top_in_gold": 0.0, "reads": model.reads,
                "done": 0.0}
    r0 = model.reads
    st, done = loop_controlled(model, start, rels, rho=rho, wide=2,
                               stop_on=(rel_ids if stop else None))
    hop_reads = model.reads - r0
    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
    word = model.word(top[0]) if top[0] is not None else None
    reads = model.reads
    top_in_gold = float(word in q["gold"])
    recall = recall_gold(model, st, q["gold"])
    return {"hops": q["hops"], "recall": recall, "top_in_gold": top_in_gold,
            "reads": reads, "hop_reads": hop_reads, "done": float(done)}


def _mean_ci(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "ci95": [m, m], "sd": 0.0, "n": n}
    se = float(v.std(ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.975, n - 1) * se)
    return {"mean": m, "ci95": [m - h, m + h], "sd": float(v.std(ddof=1)), "n": n}


def _summ(by_seed, key):
    return _mean_ci([r[key] for r in by_seed])


def main():
    t0 = time.time()
    out = {
        "config": {"seeds": SEEDS, "tune": TUNE, "heldout": HELDOUT, "degrees": list(DEGREES),
                   "obs": list(OBS), "beams": list(BEAMS), "queries_per_world": NQ,
                   "rhos": list(RHOS), "entities": ENTITIES, "relations": RELS},
        "models": [], "composition": {}, "controller": {"tune": {}, "chosen": {},
        "heldout": {}}, "more_corpus": {}, "materialised": {},
    }
    # per (degree, obs) we keep per-seed aggregates of every beam and every policy
    comp = {}       # (deg, obs, seed) -> {beam: {hop: {...}, "pooled": {...}}}
    ctrl = {}       # (deg, obs, seed) -> {policy: {"pooled": {...}, h: {...}}}
    more = []       # per (deg, seed): obs 0.4 h=2, one read vs the loop
    mat = {}        # (deg, seed, hop) -> ratios

    for deg in DEGREES:
        for seed in SEEDS:
            world = make_world(ENTITIES, RELS, deg, seed=seed)
            queries = make_queries(world, NQ, (1, 2, 3), seed=seed + 50)
            for obs in OBS:
                text, nf = corpus_text(world, obs=obs, seed=seed + 1000)
                tag = "ws_d%d_s%d_o%d" % (deg, seed, int(obs * 100))
                path, info = _build(text, tag)
                m = FileModel(path)
                rel_ids = {m.word_id(r) for r in world["relations"]}
                out["models"].append({"degree": deg, "seed": seed, "obs": obs,
                                      "facts": nf, "vocab": info["vocab"],
                                      "tokens": info["tokens"], "ctx_keys": info["ctx_keys"],
                                      "bytes": info["bytes"]})
                per = {}
                for beam in BEAMS:
                    rows = [_one(m, q, beam) for q in queries]
                    byh = {}
                    for h in (1, 2, 3):
                        sub = [r for r in rows if r["hops"] == h]
                        byh[h] = {k: float(np.mean([r[k] for r in sub]))
                                  for k in ("recall", "reads", "hop_reads", "top_in_gold", "conf")}
                        byh[h]["n"] = len(sub)
                    byh["pooled"] = {k: float(np.mean([r[k] for r in rows]))
                                     for k in ("recall", "reads", "hop_reads", "top_in_gold", "conf")}
                    per[beam] = byh
                comp[(deg, obs, seed)] = per
                # controller grid
                pol = {}
                for rho in RHOS:
                    for stop in (False, True):
                        rows = [_controlled(m, q, rel_ids, rho, stop) for q in queries]
                        key = "rho=%.2f%s" % (rho, "+stop" if stop else "")
                        d = {}
                        for h in (1, 2, 3):
                            sub = [r for r in rows if r["hops"] == h]
                            d[h] = {k: float(np.mean([r[k] for r in sub]))
                                    for k in ("recall", "reads", "hop_reads", "top_in_gold", "done")}
                        d["pooled"] = {k: float(np.mean([r[k] for r in rows]))
                                       for k in ("recall", "reads", "hop_reads", "top_in_gold", "done")}
                        pol[key] = d
                ctrl[(deg, obs, seed)] = pol
            # more corpus of the same form, at obs 0.4, on the two-hop queries only
            text, nf = corpus_text(world, obs=0.4, seed=seed + 1000)
            tag = "ws_d%d_s%d_o40" % (deg, seed)
            path, info = _build(text, tag)
            m = FileModel(path)
            q2 = [q for q in queries if q["hops"] == 2]
            one = [_one(m, {"hops": 2, "start": q["start"], "rels": q["rels"][:1],
                            "gold": q["gold"]}, beam=2) for q in q2]
            looped = [_one(m, q, beam=2) for q in q2]
            more.append({"degree": deg, "seed": seed, "facts": nf,
                         "one_hop_recall": float(np.mean([r["recall"] for r in one])),
                         "compose_recall": float(np.mean([r["recall"] for r in looped])),
                         "compose_reads": float(np.mean([r["reads"] for r in looped]))})
            # materialised tables: structural cost only (no queries)
            for h in (1, 2, 3):
                import itertools
                seqs = [list(t) for t in itertools.product(world["relations"], repeat=h)]
                text = _composed(world, seqs, seed=h)
                tag = "ws_comp_d%d_s%d_h%d" % (deg, seed, h)
                _, cinfo = _build(text, tag)
                if deg == DEGREES[0] and seed == SEEDS[0] and h == 1:
                    pass
                base = [r for r in out["models"] if r["degree"] == deg and r["seed"] == seed
                        and r["obs"] == 1.0][0]
                mat[(deg, seed, h)] = {"key_ratio": cinfo["ctx_keys"] / base["ctx_keys"],
                                       "byte_ratio": cinfo["bytes"] / base["bytes"]}
            print("deg %d seed %d done (%.0f s)" % (deg, seed, time.time() - t0), flush=True)

    # ---- aggregate composition over seeds ----
    for deg in DEGREES:
        out["composition"][deg] = {}
        for obs in OBS:
            out["composition"][deg][obs] = {}
            for beam in BEAMS:
                entry = {}
                for h in (1, 2, 3, "pooled"):
                    entry[h] = {}
                    for k in ("recall", "reads", "top_in_gold"):
                        entry[h][k] = _mean_ci(
                            [comp[(deg, obs, s)][beam][h][k] for s in SEEDS])
                out["composition"][deg][obs][beam] = entry

    # ---- controller: choose on the tuning seeds, report on the held-out seeds ----
    crit = 0.98   # keep at least 98% of the fixed beam -2 recall on the tuning seeds
    for obs in OBS:
        tune_tab = {}
        for deg in DEGREES:
            for key in ctrl[(deg, obs, SEEDS[0])]:
                rec = float(np.mean([ctrl[(deg, obs, s)][key]["pooled"]["recall"] for s in TUNE]))
                rd = float(np.mean([ctrl[(deg, obs, s)][key]["pooled"]["reads"] for s in TUNE]))
                tune_tab[key] = {"recall": rec, "reads": rd}
        base_key = "rho=0.00"
        base_rec = tune_tab[base_key]["recall"]
        ok = {k: v for k, v in tune_tab.items() if v["recall"] >= crit * base_rec}
        best = min(ok.items(), key=lambda kv: kv[1]["reads"])
        chosen = best[0]
        out["controller"]["tune"][obs] = {"table": tune_tab, "base_key": base_key,
                                          "criterion": "min reads s.t. recall >= %.2f x beam2 on tuning seeds" % crit,
                                          "chosen": chosen}
        out["controller"]["chosen"][obs] = chosen
        # held-out: the chosen policy against the fixed beam 2 (rho=0) on HELDOUT seeds
        held = {}
        for name, key in (("beam2", base_key), ("chosen", chosen)):
            entry = {}
            for deg in DEGREES:
                entry[deg] = {}
                for h in (1, 2, 3, "pooled"):
                    rec = _mean_ci([ctrl[(deg, obs, s)][key][h]["recall"] for s in HELDOUT])
                    rd = _mean_ci([ctrl[(deg, obs, s)][key][h]["reads"] for s in HELDOUT])
                    entry[deg][h] = {"recall": rec["mean"], "recall_ci95": rec["ci95"],
                                     "reads": rd["mean"], "reads_ci95": rd["ci95"]}
            held[name] = entry
        # paired difference of reads on held-out seeds (chosen - beam2), per degree
        for deg in DEGREES:
            d = [ctrl[(deg, obs, s)][chosen]["pooled"]["reads"]
                 - ctrl[(deg, obs, s)][base_key]["pooled"]["reads"] for s in HELDOUT]
            held.setdefault("delta_reads", {}).setdefault(deg, _mean_ci(d))
            dr = [ctrl[(deg, obs, s)][chosen]["pooled"]["recall"]
                  - ctrl[(deg, obs, s)][base_key]["pooled"]["recall"] for s in HELDOUT]
            held.setdefault("delta_recall", {}).setdefault(deg, _mean_ci(dr))
        out["controller"]["heldout"][obs] = held

    # ---- more corpus ----
    out["more_corpus"] = {
        "one_hop": _mean_ci([r["one_hop_recall"] for r in more]),
        "compose": _mean_ci([r["compose_recall"] for r in more]),
        "compose_reads": _mean_ci([r["compose_reads"] for r in more]),
        "by_seed": more,
    }

    # ---- materialised ----
    for deg in DEGREES:
        out["materialised"][deg] = {}
        for h in (1, 2, 3):
            out["materialised"][deg][h] = {
                "key_ratio": _mean_ci([mat[(deg, s, h)]["key_ratio"] for s in SEEDS]),
                "byte_ratio": _mean_ci([mat[(deg, s, h)]["byte_ratio"] for s in SEEDS]),
            }

    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(EVAL, "seeds.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("COMPOSITION (mean over %d seeds, 95%% t-interval)" % len(SEEDS))
    for deg in DEGREES:
        for obs in OBS:
            for beam in BEAMS:
                e = out["composition"][deg][obs][beam]
                print("  d%d obs %.1f beam %d: " % (deg, obs, beam) + "  ".join(
                    "h=%s rec %.3f [%.3f,%.3f] reads %.1f" % (
                        h, e[h]["recall"]["mean"], e[h]["recall"]["ci95"][0],
                        e[h]["recall"]["ci95"][1], e[h]["reads"]["mean"])
                    for h in (1, 2, 3)))
    print("CONTROLLER (chosen on tuning seeds, scored on held-out seeds)")
    for obs in OBS:
        ch = out["controller"]["chosen"][obs]
        h = out["controller"]["heldout"][obs]
        print("  obs %.1f chose %s" % (obs, ch))
        for deg in DEGREES:
            print("    d%d pooled: beam2 rec %.3f reads %.2f | chosen rec %.3f reads %.2f | d_reads %.2f %s d_recall %.3f" % (
                deg, h["beam2"][deg]["pooled"]["recall"], h["beam2"][deg]["pooled"]["reads"],
                h["chosen"][deg]["pooled"]["recall"], h["chosen"][deg]["pooled"]["reads"],
                h["delta_reads"][deg]["mean"], h["delta_reads"][deg]["ci95"],
                h["delta_recall"][deg]["mean"]))
            for hh in (1, 2, 3):
                print("      h=%d beam2 rec %.3f reads %.1f | chosen rec %.3f reads %.1f" % (
                    hh, h["beam2"][deg][hh]["recall"], h["beam2"][deg][hh]["reads"],
                    h["chosen"][deg][hh]["recall"], h["chosen"][deg][hh]["reads"]))
    mc = out["more_corpus"]
    print("MORE CORPUS obs 0.4 h=2: one read %.3f [%.3f,%.3f], compose %.3f [%.3f,%.3f], reads %.1f" % (
        mc["one_hop"]["mean"], mc["one_hop"]["ci95"][0], mc["one_hop"]["ci95"][1],
        mc["compose"]["mean"], mc["compose"]["ci95"][0], mc["compose"]["ci95"][1],
        mc["compose_reads"]["mean"]))
    for deg in DEGREES:
        for hh in (1, 2, 3):
            mm = out["materialised"][deg][hh]
            print("MATERIALISED d%d h=%d keys x%.2f bytes x%.2f" % (
                deg, hh, mm["key_ratio"]["mean"], mm["byte_ratio"]["mean"]))
    print("seconds", out["seconds"])


def _composed(world, seqs, seed):
    import random
    rows = []
    for seq in seqs:
        comp = "".join(seq)
        for x in world["entities"]:
            for z in sorted(reach(world, x, seq)):
                rows.append("%s %s %s ." % (x, comp, z))
    random.Random(seed).shuffle(rows)
    return "".join(r + "\n" for r in rows)


if __name__ == "__main__":
    main()
