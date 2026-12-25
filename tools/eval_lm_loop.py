"""What the loop does to text when nothing anchors it.

On the relational world a hop is anchored by a relation word, so the loop walks a path.
On text there is no relation word: iterating the read-out is iterating a map on the
vocabulary, f(w) = argmax_y p(y | w) (the trigram read-out with the one-word context w,
special tokens masked as in the world read-out).  On a finite vocabulary every orbit
ends in a cycle; this measures the cycles, the basins, the transient, and the page
reads one step costs.

Run:  python3 tools/eval_lm_loop.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import FileModel
from loopread.readout import SPECIALS, _top

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
DATA = os.path.join(ROOT, "data")


def main():
    t0 = time.time()
    m = FileModel(os.path.join(DATA, "wt103_1m.loop"), cache=4096)
    m.reset()
    f = {}
    special_top = 0
    for w in range(SPECIALS, m.vocab):
        p = m.next_dist([w])
        if int(p.argmax()) < SPECIALS:
            special_top += 1
        keep = _top(p, 1)
        if keep:
            f[w] = keep[0][0]
    reads_per_step = m.reads / len(f)

    # cycles of the functional graph
    done = set()
    cycles = []
    for start in f:
        if start in done:
            continue
        path = []
        at = {}
        x = start
        while x in f and x not in done and x not in at:
            at[x] = len(path)
            path.append(x)
            x = f[x]
        if x in at:
            cycles.append(path[at[x]:])
        done.update(path)

    # basins and distance to the cycle
    root = {}
    for ci, cyc in enumerate(cycles):
        for y in cyc:
            root[y] = ci
    dist = {}
    for ci, cyc in enumerate(cycles):
        for y in cyc:
            dist[y] = 0
    for x in f:
        trail = []
        y = x
        while y not in dist and y in f:
            trail.append(y)
            y = f[y]
        d0 = dist.get(y, 0)
        for i, z in enumerate(reversed(trail)):
            d0 += 1
            dist[z] = d0
            root[z] = root.get(y)

    basins = Counter(root[x] for x in f if root.get(x) is not None)
    lens = Counter(len(c) for c in cycles)
    top = []
    for ci, n in basins.most_common(10):
        cyc = cycles[ci]
        top.append({"basin": n, "cycle_length": len(cyc),
                    "cycle": [m.word(w) for w in cyc],
                    "basin_share": n / len(f)})
    out = {
        "vocab": m.vocab, "map": "f(w) = argmax_y p(y | w), specials masked",
        "nodes": len(f), "cycles": len(cycles),
        "cycle_lengths": {str(k): v for k, v in sorted(lens.items())},
        "cycles_by_length": [{"length": k, "n_cycles": v} for k, v in sorted(lens.items())],
        "max_cycle": max(lens) if lens else 0,
        "max_transient": max(dist.values()) if dist else 0,
        "mean_transient": sum(dist.values()) / len(dist) if dist else 0.0,
        "largest_basins": top,
        "special_argmax_fraction": special_top / max(1, len(f)),
        "reads_per_step": reads_per_step,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(EVAL, "lm_loop.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("nodes %d, cycles %d, max cycle %d, max transient %d, mean transient %.2f"
          % (out["nodes"], out["cycles"], out["max_cycle"], out["max_transient"],
             out["mean_transient"]))
    print("cycle lengths (length: cycles):", out["cycle_lengths"])
    print("special tokens that would have been the raw argmax: %.1f%%"
          % (100 * out["special_argmax_fraction"]))
    for b in top[:8]:
        print("  basin %5d (%4.1f%%)  cycle of %d: %s"
              % (b["basin"], 100 * b["basin_share"], b["cycle_length"],
                 " -> ".join(b["cycle"][:8]) + (" -> ..." if len(b["cycle"]) > 8 else "")))
    print("reads per step %.2f, seconds %s" % (out["reads_per_step"], out["seconds"]))


if __name__ == "__main__":
    main()
