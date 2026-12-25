"""Ask the model a query: one or more relation hops from a start word.

    python3 -m loopread.ask MODEL START REL [REL ...] [--beam 2] [--top 6]

Prints the read-out at every hop and the answer distribution at the end.  Reads are
counted from the start of the query, word lookups included, as in tools/eval_world.py.
"""
from __future__ import annotations

import argparse

from .model import FileModel
from .readout import one_hop


def show(model, state, top=6):
    bits = sorted(state.items(), key=lambda kv: -kv[1])[:top]
    return ", ".join("%s %.3f" % (model.word(w), p) for w, p in bits)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="loopread.ask")
    ap.add_argument("model")
    ap.add_argument("start")
    ap.add_argument("rels", nargs="+")
    ap.add_argument("--beam", type=int, default=2)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args(argv)
    m = FileModel(a.model)
    m.reset()
    s = m.word_id(a.start)
    if s is None:
        raise SystemExit("start word not in the model's dictionary: %s" % a.start)
    rels = []
    for rel in a.rels:
        r = m.word_id(rel)
        if r is None:
            raise SystemExit("relation word not in the model's dictionary: %s" % rel)
        rels.append(r)
    print("start: %s   (%d reads after the query's word lookups)" % (a.start, m.reads))
    state = {s: 1.0}
    for t, (rel, r) in enumerate(zip(a.rels, rels), 1):
        state = one_hop(m, state, r, beam=a.beam)
        print("hop %d  %-8s ->  %-52s  (%d reads)" % (t, rel, show(m, state, a.top), m.reads))
    print("answer: %s" % show(m, state, a.top))
    print("support: %d words, total weight %.3f, %d reads" % (len(state), sum(state.values()), m.reads))


if __name__ == "__main__":
    main()
