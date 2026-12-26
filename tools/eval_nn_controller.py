"""The controller on the learned read-out: chosen on one half, scored on the other.

tools/eval_nn_world.py pools the ten seeds at every observation level.  This script
applies the same selection rule as tools/eval_seeds.py does for the count table: for
each observation level the policy (rho, stop rule) that spends the fewest pooled reads
while keeping at least 98% of the pooled recall of the fixed beam of two is chosen on
the tuning seeds 101..105, and is then scored, unaltered, on the held-out seeds
106..110 as a paired difference across the five worlds.

    python3 tools/eval_nn_controller.py

Reads eval/nn_world_parts/*.json; writes eval/nn_world_controller.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
PARTS = os.path.join(EVAL, "nn_world_parts")
OUT = os.path.join(EVAL, "nn_world_controller.json")

SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
TUNE = SEEDS[:5]
HELDOUT = SEEDS[5:]
DEGREES = [2, 3]
OBS = [1.0, 0.8, 0.5]
CRIT = 0.98


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "ci95": [m, m], "sd": 0.0, "n": n}
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": m, "ci95": [m - h, m + h], "sd": float(v.std(ddof=1)), "n": n}


def main():
    parts = {}
    for name in sorted(os.listdir(PARTS)):
        if not name.endswith(".json"):
            continue
        p = json.load(open(os.path.join(PARTS, name)))
        parts[(p["degree"], p["obs"], p["seed"])] = p
    missing = [(d, o, s) for d in DEGREES for o in OBS for s in SEEDS
               if (d, o, s) not in parts]
    if missing:
        raise SystemExit("missing %d world parts, e.g. %s" % (len(missing), missing[:3]))
    out = {"config": {"seeds": SEEDS, "tune": TUNE, "heldout": HELDOUT,
                      "degrees": DEGREES, "obs": OBS, "criterion": CRIT},
           "obs": {}}
    for obs in OBS:
        keys = list(parts[(2, obs, 101)]["controller"].keys())
        tune_tab = {}
        for key in keys:
            rec = float(np.mean([parts[(d, obs, s)]["controller"][key]["pooled"]["recall"]
                                 for d in DEGREES for s in TUNE]))
            rd = float(np.mean([parts[(d, obs, s)]["controller"][key]["pooled"]["reads"]
                                for d in DEGREES for s in TUNE]))
            tune_tab[key] = {"recall": rec, "reads": rd}
        base_key = "rho=0.00"
        ok = {k: v for k, v in tune_tab.items() if v["recall"] >= CRIT * tune_tab[base_key]["recall"]}
        chosen = min(ok.items(), key=lambda kv: kv[1]["reads"])[0]
        held = {}
        for name, key in (("beam2", base_key), ("chosen", chosen)):
            entry = {}
            for d in DEGREES:
                entry[str(d)] = {}
                for h in ("1", "2", "3", "pooled"):
                    r = mean_ci([parts[(d, obs, s)]["controller"][key][h]["recall"]
                                 for s in HELDOUT])
                    w = mean_ci([parts[(d, obs, s)]["controller"][key][h]["reads"]
                                 for s in HELDOUT])
                    entry[str(d)][h] = {"recall": r["mean"], "recall_ci95": r["ci95"],
                                        "reads": w["mean"], "reads_ci95": w["ci95"]}
            held[name] = entry
        for d in DEGREES:
            dr = [parts[(d, obs, s)]["controller"][chosen]["pooled"]["reads"]
                  - parts[(d, obs, s)]["controller"][base_key]["pooled"]["reads"]
                  for s in HELDOUT]
            dc = [parts[(d, obs, s)]["controller"][chosen]["pooled"]["recall"]
                  - parts[(d, obs, s)]["controller"][base_key]["pooled"]["recall"]
                  for s in HELDOUT]
            held.setdefault("delta_reads", {})[str(d)] = mean_ci(dr)
            held.setdefault("delta_recall", {})[str(d)] = mean_ci(dc)
        out["obs"][str(obs)] = {"tune": {"table": tune_tab, "base_key": base_key,
                                         "criterion": CRIT, "chosen": chosen},
                                "chosen": chosen, "heldout": held}
        print("obs %.1f: chosen %s (tune reads %.2f, recall %.3f); held-out d%d: %.2f reads, %.3f recall"
              % (obs, chosen, tune_tab[chosen]["reads"], tune_tab[chosen]["recall"],
                 DEGREES[0], held["delta_reads"][str(DEGREES[0])]["mean"],
                 held["delta_recall"][str(DEGREES[0])]["mean"]))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    main()
