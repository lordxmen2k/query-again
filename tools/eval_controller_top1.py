"""Does the controller keep the top-1 answer?  Held-out worlds only.

The seeds sweep stored recall and reads of the controlled policies; this script adds
the top-1 test (is the top word of the final state in the gold set?) for the two
policies compared in Table 3 of the paper: the fixed beam of two and the controller
policy chosen on the tuning worlds.  Writes eval/controller_top1.json.

Run:  python3 tools/eval_controller_top1.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel
from loopread.readout import loop, loop_controlled, recall_gold
from loopread.world import make_queries, make_world

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EVAL = os.path.join(ROOT, "eval")

HELDOUT = list(range(106, 111))
DEGREES = (2, 3)
OBS = (1.0, 0.8, 0.5)
CHOSEN = {"1.0": (0.0, False), "0.8": (0.10, True), "0.5": (0.20, True)}


def _run(m, q, rel_ids, rho, stop):
    m.reset()
    start = m.word_id(q["start"])
    rels = [m.word_id(r) for r in q["rels"]]
    if start is None or any(r is None for r in rels):
        return 0.0
    if stop or rho > 0:
        st, _ = loop_controlled(m, start, rels, rho=rho, wide=2,
                                stop_on=(rel_ids if stop else None))
    else:
        st = loop(m, start, rels, beam=2)
    if not st:
        return 0.0
    top = max(st.items(), key=lambda kv: kv[1])[0]
    w = m.word(top)
    hit = float(w in q["gold"])
    recall_gold(m, st, q["gold"])
    return hit


def main():
    out = {"heldout_seeds": HELDOUT, "obs": {}, "n_queries_per_cell": 0}
    for deg in DEGREES:
        for seed in HELDOUT:
            world = make_world(200, 4, deg, seed=seed)
            queries = make_queries(world, 120, (1, 2, 3), seed=seed + 50)
            for obs in OBS:
                path = os.path.join(DATA, "ws_d%d_s%d_o%d.loop" % (deg, seed, int(obs * 100)))
                m = FileModel(path)
                rel_ids = {m.word_id(r) for r in world["relations"]}
                rho, stop = CHOSEN["%.1f" % obs]
                for name, (rr, ss) in (("beam2", (0.0, False)), ("chosen", (rho, stop))):
                    d = out["obs"].setdefault("%.1f" % obs, {}).setdefault(name, {})
                    d = d.setdefault(str(deg), {})
                    hits = [_run(m, q, rel_ids, rr, ss) for q in queries if q["hops"] == 3]
                    d.setdefault("h3", []).append(float(np.mean(hits)))
                    hits1 = [_run(m, q, rel_ids, rr, ss) for q in queries if q["hops"] == 1]
                    d.setdefault("h1", []).append(float(np.mean(hits1)))
    for obs in out["obs"]:
        for name in out["obs"][obs]:
            for deg in out["obs"][obs][name]:
                for h in ("h1", "h3"):
                    v = out["obs"][obs][name][deg][h]
                    out["obs"][obs][name][deg][h] = {"mean": float(np.mean(v)),
                                                     "n_worlds": len(v)}
    with open(os.path.join(EVAL, "controller_top1.json"), "w") as f:
        json.dump(out, f, indent=1)
    for obs in ("1.0", "0.8", "0.5"):
        for deg in ("2", "3"):
            b = out["obs"][obs]["beam2"][deg]
            c = out["obs"][obs]["chosen"][deg]
            print("obs %s d%s: top-1 h=1 %.3f -> %.3f | h=3 %.3f -> %.3f (beam2 -> chosen)"
                  % (obs, deg, b["h1"]["mean"], c["h1"]["mean"],
                     b["h3"]["mean"], c["h3"]["mean"]))


if __name__ == "__main__":
    main()
