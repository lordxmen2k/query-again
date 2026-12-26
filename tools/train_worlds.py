"""Train every world model of the learned-read-out sweep in one process.

One .nn file per world: worlds are ws_d<deg>_s<seed>_o<obs>.txt and the model is
nw_d<deg>_s<seed>_o<obs>.nn (the same seeds, degrees and observations as the
count table in eval/seeds.json).  Training many small transformers as separate
subprocesses pays for the torch import each time, which on a slow disk costs
more than the training itself, so the sweep trains them in a loop here.

    /workspace/.venv/bin/python tools/train_worlds.py \
        --seeds 101,102,103,104,105,106,107,108,109,110 --degrees 2,3 \
        --obs 1.0,0.8,0.5

Existing .nn files are skipped unless --force.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

DATA = os.path.join(ROOT, "data")
TRAIN = {"vocab": 2000, "d_model": 64, "n_layer": 2, "n_head": 4, "ctx": 8,
         "batch": 512, "epochs": 300, "lr": 3e-3, "seed": 0}


def tag_of(deg, seed, obs):
    return "nw_d%d_s%d_o%d" % (deg, seed, int(round(obs * 100)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101,102,103,104,105,106,107,108,109,110")
    ap.add_argument("--degrees", default="2,3")
    ap.add_argument("--obs", default="1.0,0.8,0.5")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from train_nn import train_one

    seeds = [int(x) for x in a.seeds.split(",")]
    degrees = [int(x) for x in a.degrees.split(",")]
    obs_list = [float(x) for x in a.obs.split(",")]
    t0 = time.time()
    todo = []
    for deg in degrees:
        for seed in seeds:
            for obs in obs_list:
                tag = tag_of(deg, seed, obs)
                corpus = os.path.join(DATA, "ws_d%d_s%d_o%d.txt"
                                      % (deg, seed, int(round(obs * 100))))
                if not os.path.exists(corpus):
                    print("skip %s: no corpus" % tag, flush=True)
                    continue
                todo.append((tag, corpus))
    print("%d worlds to train, %d already done"
          % (len(todo), sum(os.path.exists(os.path.join(DATA, t + ".nn"))
                            for t, _ in todo)), flush=True)
    for i, (tag, corpus) in enumerate(todo):
        out = os.path.join(DATA, tag)
        if os.path.exists(out + ".nn") and not a.force:
            continue
        t1 = time.time()
        cfg = dict(TRAIN)
        if a.epochs:
            cfg["epochs"] = a.epochs
        meta = train_one(corpus, out, vocab=cfg["vocab"], d_model=cfg["d_model"],
                         n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                         ctx=cfg["ctx"], batch=cfg["batch"], epochs=cfg["epochs"],
                         lr=cfg["lr"], seed=cfg["seed"], threads=a.threads,
                         quiet=True)
        print("trained %s: %.0f s, %d params, %d pages"
              % (tag, time.time() - t1, meta["config"]["params"],
                 meta["file"]["pages"]), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
