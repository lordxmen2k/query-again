"""The worlds read by a learned read-out.

tools/eval_seeds.py measured the loop on a count table: p(. | x, r) is a discounted
lookup of the counts stored under the context.  This script asks the same questions
of a map that is learned: for every world a small transformer (64 wide, two layers,
eight-word window, tools/train_nn.py) is trained on that world's corpus and written
as a paged .nn file, and the very same queries, beams, odds gate and checkpoint are
run through loopread.nn.NeuralModel.  Reads are the pages the forward pass touches;
the world sweep uses cache=0, so a hop is the full model read.

    python3 tools/eval_nn_world.py --seeds 101,102,103,104,105 \\
        --degrees 2,3 --obs 1.0,0.8,0.5
    (run with the torch interpreter: training needs torch; inference does not)

Writes eval/nn_world.json (and one part file per world under eval/nn_world_parts/ so
an interrupted sweep resumes without retraining).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from loopread.nn import NeuralModel
from loopread.readout import loop, loop_controlled, recall_gold
from loopread.world import make_queries, make_world

DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")
PARTS = os.path.join(EVAL, "nn_world_parts")
os.makedirs(PARTS, exist_ok=True)

NQ = 120
ENTITIES, RELS = 200, 4
BINS = [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.8), (0.8, 1.01)]
TRAIN = {"vocab": 2000, "d_model": 64, "n_layer": 2, "n_head": 4, "ctx": 8,
         "batch": 512, "epochs": 300, "lr": 3e-3, "seed": 0}


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "ci95": [m, m], "sd": 0.0, "n": n}
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": m, "ci95": [m - h, m + h], "sd": float(v.std(ddof=1)), "n": n}


def tag_of(deg, seed, obs):
    return "nw_d%d_s%d_o%d" % (deg, seed, int(round(obs * 100)))


def ensure_model(deg, seed, obs, epochs=None, force=False):
    """Return the .nn path of a world; training is tools/train_worlds.py's job.

    (This used to spawn tools/train_nn.py per world.  Importing torch takes
    longer than training a world here, so the sweep trains all of them in one
    process first and this only checks the file is there.)
    """
    tag = tag_of(deg, seed, obs)
    out = os.path.join(DATA, tag)
    nn_path = out + ".nn"
    if force or not os.path.exists(nn_path):
        raise SystemExit("missing %s -- run tools/train_worlds.py first" % nn_path)
    with open(out + ".json") as f:
        meta = json.load(f)
    return nn_path, meta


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
            "top_in_gold": top_in_gold, "reads": reads,
            "hop_reads": hop_reads, "conf": float(top[1])}


def controlled(model, q, rel_ids, rho, stop):
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return {"hops": q["hops"], "recall": 0.0, "top_in_gold": 0.0, "reads": model.reads,
                "done": 0.0}
    r0 = model.reads
    st, done = loop_controlled(model, start, rels, rho=rho, wide=2,
                               stop_on=(rel_ids if stop else None))
    top = max(st.items(), key=lambda kv: kv[1]) if st else (None, 0.0)
    word = model.word(top[0]) if top[0] is not None else None
    reads = model.reads
    top_in_gold = float(word in q["gold"])
    recall = recall_gold(model, st, q["gold"])
    return {"hops": q["hops"], "recall": recall, "top_in_gold": top_in_gold,
            "reads": reads, "hop_reads": reads - r0, "done": float(done)}


def one_world(deg, seed, obs, beams, rhos, epochs=None, force=False):
    tag = tag_of(deg, seed, obs)
    part = os.path.join(PARTS, tag + ".json")
    if os.path.exists(part) and not force:
        with open(part) as f:
            return json.load(f)
    t0 = time.time()
    nn_path, meta = ensure_model(deg, seed, obs, epochs=epochs, force=force)
    world = make_world(ENTITIES, RELS, deg, seed=seed)
    queries = make_queries(world, NQ, (1, 2, 3), seed=seed + 50)
    m = NeuralModel(nn_path, cache=0)
    rel_ids = {m.word_id(r) for r in world["relations"]}
    out = {"degree": deg, "seed": seed, "obs": obs, "tag": tag,
           "model": {"pages": m.n_pages, "bytes": m.n_pages * 4096,
                     "params": meta["config"].get("params"),
                     "param_bytes": meta.get("file", {}).get("param_bytes_f16"),
                     "vocab": m.vocab, "seconds": meta.get("seconds")},
           "composition": {}, "controller": {}, "calib": []}
    for beam in beams:
        rows = [one(m, q, beam) for q in queries]
        entry = {}
        for h in (1, 2, 3, "pooled"):
            sub = rows if h == "pooled" else [r for r in rows if r["hops"] == h]
            entry[str(h)] = {k: float(np.mean([r[k] for r in sub]))
                             for k in ("recall", "reads", "hop_reads", "top_in_gold", "conf")}
            entry[str(h)]["n"] = len(sub)
        out["composition"][str(beam)] = entry
        if beam == 2:
            out["calib"] = [{"conf": r["conf"], "hit": r["top_in_gold"]}
                            for r in rows if r["hops"] == 2]
    for rho in rhos:
        for stop in (False, True):
            rows = [controlled(m, q, rel_ids, rho, stop) for q in queries]
            key = "rho=%.2f%s" % (rho, "+stop" if stop else "")
            entry = {}
            for h in (1, 2, 3, "pooled"):
                sub = rows if h == "pooled" else [r for r in rows if r["hops"] == h]
                entry[str(h)] = {k: float(np.mean([r[k] for r in sub]))
                                 for k in ("recall", "reads", "hop_reads", "top_in_gold", "done")}
            out["controller"][key] = entry
    out["seconds"] = round(time.time() - t0, 1)
    with open(part, "w") as f:
        json.dump(out, f)
    print("%s done: beam2 h3 recall %.3f reads %.1f (%.0f s)"
          % (tag, out["composition"]["2"]["3"]["recall"],
             out["composition"]["2"]["3"]["reads"], time.time() - t0), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--degrees", default="2,3")
    ap.add_argument("--obs", default="1.0,0.8,0.5")
    ap.add_argument("--beams", default="1,2,4")
    ap.add_argument("--rhos", default="0.0,0.01,0.02,0.05,0.1,0.2,0.5,1.0")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=os.path.join(EVAL, "nn_world.json"))
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    degrees = [int(x) for x in a.degrees.split(",")]
    obs_list = [float(x) for x in a.obs.split(",")]
    beams = [int(x) for x in a.beams.split(",")]
    rhos = [float(x) for x in a.rhos.split(",")]
    t0 = time.time()
    worlds = []
    for deg in degrees:
        for seed in seeds:
            for obs in obs_list:
                worlds.append(one_world(deg, seed, obs, beams, rhos,
                                        epochs=a.epochs or None, force=a.force))

    out = {"config": {"seeds": seeds, "degrees": degrees, "obs": obs_list,
                      "beams": beams, "rhos": rhos, "queries_per_world": NQ,
                      "entities": ENTITIES, "relations": RELS,
                      "train": TRAIN, "worlds": len(worlds)},
           "composition": {}, "controller": {}, "calibration": {}, "worlds": []}
    for w in worlds:
        out["worlds"].append({"degree": w["degree"], "seed": w["seed"], "obs": w["obs"],
                              "tag": w["tag"], "model": w["model"]})
    for deg in degrees:
        out["composition"][str(deg)] = {}
        out["controller"][str(deg)] = {}
        for obs in obs_list:
            sel = [w for w in worlds if w["degree"] == deg and w["obs"] == obs]
            if not sel:
                continue
            comp = {}
            for beam in beams:
                b = str(beam)
                comp[b] = {}
                for h in ("1", "2", "3", "pooled"):
                    comp[b][h] = {k: mean_ci([w["composition"][b][h][k] for w in sel])
                                  for k in ("recall", "reads", "hop_reads", "top_in_gold",
                                            "conf")}
            out["composition"][str(deg)][str(obs)] = comp
            ctrl = {}
            keys = list(sel[0]["controller"])
            for key in keys:
                ctrl[key] = {}
                for h in ("1", "2", "3", "pooled"):
                    ctrl[key][h] = {k: mean_ci([w["controller"][key][h][k] for w in sel])
                                    for k in ("recall", "reads", "hop_reads", "top_in_gold",
                                              "done")}
            out["controller"][str(deg)][str(obs)] = ctrl
    for obs in obs_list:
        sel = [w for w in worlds if w["obs"] == obs]
        rows, per_world = [], []
        for w in sel:
            r = w["calib"]
            rows.extend(r)
            per_world.append(r)
        table = []
        for lo, hi in BINS:
            sub = [r for r in rows if lo <= r["conf"] < hi]
            per = []
            for w in per_world:
                s = [r for r in w if lo <= r["conf"] < hi]
                if s:
                    per.append(float(np.mean([r["hit"] for r in s])))
            table.append({"lo": lo, "hi": hi, "n": len(sub),
                          "conf": float(np.mean([r["conf"] for r in sub])) if sub else None,
                          "acc": float(np.mean([r["hit"] for r in sub])) if sub else None,
                          "n_worlds": len(per),
                          "acc_worlds": float(np.mean(per)) if per else None})
        n = len(rows)
        ece = float(sum(b["n"] * abs(b["acc"] - b["conf"]) for b in table if b["n"]) / n) if n else None
        out["calibration"][str(obs)] = {
            "n": n, "acc": float(np.mean([r["hit"] for r in rows])) if rows else None,
            "conf": float(np.mean([r["conf"] for r in rows])) if rows else None,
            "ece": ece, "bins": table, "worlds": len(sel)}
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.0f s)" % (a.out, time.time() - t0))
    for deg in degrees:
        for obs in obs_list:
            if str(deg) in out["composition"] and str(obs) in out["composition"][str(deg)]:
                c = out["composition"][str(deg)][str(obs)]["2"]
                print("d%d obs%.1f beam2: " % (deg, obs) + " | ".join(
                    "h%s r=%.3f reads=%.1f" % (h, c[h]["recall"]["mean"], c[h]["reads"]["mean"])
                    for h in ("1", "2", "3")))
    for obs in obs_list:
        c = out["calibration"][str(obs)]
        print("calib obs%.1f n=%d acc %.3f ECE %.3f" % (obs, c["n"], c["acc"] or 0, c["ece"] or 0))


if __name__ == "__main__":
    main()
