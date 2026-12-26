"""A world from nothing: make it, write it, build it, loop it.

    python3 examples/quickstart.py

No data download, no torch: a 200-entity relation world, its corpus at 80% of the facts,
the build of a .loop file, and the loop asking two hops.  Every answer reports the page
reads it cost and the cache hits it got.
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread import Inference, build
from loopread.world import corpus_text, make_queries, make_world


def main():
    world = make_world(200, 4, degree=2, seed=101)
    text, n_kept = corpus_text(world, obs=0.8, seed=1101)
    tmp = tempfile.mkdtemp()
    corpus = os.path.join(tmp, "world.txt")
    with open(corpus, "w") as f:
        f.write(text)
    info = build(corpus, os.path.join(tmp, "world.loop"), vocab_size=2000, dev_frac=0.0)
    print("world: %d entities, %d relations, %d facts stated; file %.0f kB, %d pages"
          % (world["n_entities"], world["n_relations"], n_kept,
             info["bytes"] / 1024, info["pages"]))
    inf = Inference(os.path.join(tmp, "world.loop"))
    queries = [q for q in make_queries(world, 60, (1, 2, 3), seed=151) if q["hops"] == 2]
    shown = 0
    for q in queries:
        ans = inf.ask(q["start"], q["rels"], beam=2, top=3)
        words = [w for w, _ in ans["answer"]]
        hit = [g for g in q["gold"] if g in words]
        if not hit and shown:
            continue
        print("query: %-6s %-12s gold: %-28s | answer: %s | hops %d | reads %d | hits %d"
              % (q["start"], " ".join(q["rels"]), " ".join(q["gold"]),
                 ", ".join("%s %.3f" % (w, p) for w, p in ans["answer"]),
                 ans["hops"], ans["reads"], ans["hits"]))
        shown += 1
        if shown == 2:
            break


if __name__ == "__main__":
    main()
