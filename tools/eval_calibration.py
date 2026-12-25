"""Calibration of the read-out's top-1 mass, over the worlds of tools/eval_seeds.py.

For every (degree, seed, obs) world built by the sweep, run the two-hop queries at beam 2
and bin the top-1 mass (the state's largest weight) against whether the top word is in the
gold set.  Pooled over worlds, and per-world (for the interval).  Writes eval/calibration.json.

Run:  python3 tools/eval_calibration.py      (after tools/eval_seeds.py)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel
from loopread.readout import loop, recall_gold
from loopread.world import make_queries, make_world

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")

SEEDS = list(range(101, 111))
DEGREES = (2, 3)
OBS = (0.8, 0.5)
BINS = [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.8), (0.8, 1.01)]


def one(model, q, beam=2):
    model.reset()
    start = model.word_id(q["start"])
    rels = [model.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return None
    st = loop(model, start, rels, beam=beam)
    if not st:
        return None
    top = max(st.items(), key=lambda kv: kv[1])
    word = model.word(top[0])
    return {"conf": float(top[1]), "hit": float(word in q["gold"]),
            "recall": recall_gold(model, st, q["gold"])}


def main():
    out = {"bins": [list(b) for b in BINS], "obs": {}, "worlds": 0, "queries": 0}
    for obs in OBS:
        rows = []
        per_world = []
        for deg in DEGREES:
            for seed in SEEDS:
                path = os.path.join(DATA, "ws_d%d_s%d_o%d.loop" % (deg, seed, int(obs * 100)))
                if not os.path.exists(path):
                    continue
                world = make_world(200, 4, deg, seed=seed)
                queries = make_queries(world, 120, (1, 2, 3), seed=seed + 50)
                m = FileModel(path)
                got = [r for r in (one(m, q) for q in queries if q["hops"] == 2) if r]
                rows.extend(got)
                per_world.append(got)
        n_worlds = len(per_world)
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
                          "acc_worlds": float(np.mean(per)) if per else None,
                          "acc_worlds_sd": float(np.std(per, ddof=1)) if len(per) > 1 else None})
        # expected calibration error over the bins
        n = len(rows)
        ece = float(sum(b["n"] * abs(b["acc"] - b["conf"]) for b in table if b["n"]) / n) if n else None
        out["obs"][obs] = {"n": n, "acc": float(np.mean([r["hit"] for r in rows])),
                           "conf": float(np.mean([r["conf"] for r in rows])),
                           "recall": float(np.mean([r["recall"] for r in rows])),
                           "bins": table, "ece": ece, "worlds": n_worlds}
        out["queries"] += n
        print("obs %.1f: %d worlds, %d two-hop queries, acc %.3f, ECE %.3f"
              % (obs, n_worlds, n, out["obs"][obs]["acc"], ece), flush=True)
        for b in table:
            print("   [%.2f,%.2f) n=%4d conf %.3f acc %.3f (per-world sd %.3f, %d worlds)"
                  % (b["lo"], b["hi"], b["n"], b["conf"] or 0, b["acc"] or 0,
                     b["acc_worlds_sd"] or 0, b["n_worlds"]), flush=True)
    out["worlds"] = max(v["worlds"] for v in out["obs"].values())
    with open(os.path.join(EVAL, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote eval/calibration.json (queries %d)" % out["queries"])


if __name__ == "__main__":
    main()
