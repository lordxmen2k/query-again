"""The looped read-out: hop a distribution through the read-out with a relation word.

A query is a start id and a list of relation ids.  At hop t every word x in the state
is read out with the context (x, r_t): p(. | x, r_t); the next state is the mixture of
the kept successors weighted by the state.  beam is the number of successors kept per
state word ("the mixing read-out"); state_cap, if set, keeps the best words overall.
"""
from __future__ import annotations

import numpy as np


SPECIALS = 3  # <unk>, <bos>, <eos>: structure, never an answer


def _top(p, k):
    """The k best word ids with positive mass, specials excluded."""
    p = np.array(p, dtype=np.float64)
    p[:SPECIALS] = 0.0
    k = min(k, len(p))
    if k >= len(p):
        idx = np.arange(len(p))
    else:
        idx = np.argpartition(-p, k - 1)[:k]
        idx = idx[np.argsort(-p[idx], kind="stable")]
    out = []
    for i in idx:
        v = float(p[i])
        if v <= 0.0:
            break
        out.append((int(i), v))
    return out


def one_hop(model, state, rel_id, beam=1):
    nxt = {}
    for x, w in state.items():
        p = model.next_dist((x, rel_id))
        for y, py in _top(p, beam):
            nxt[y] = nxt.get(y, 0.0) + w * py
    s = sum(nxt.values())
    if s <= 0.0:
        return {}
    return {y: v / s for y, v in nxt.items()}


def loop(model, start_id, rel_ids, beam=1, state_cap=None):
    """Return the final state {word_id: weight}; reads are counted by the model pager."""
    state = {int(start_id): 1.0}
    for r in rel_ids:
        state = one_hop(model, state, int(r), beam=beam)
        if state_cap is not None and len(state) > state_cap:
            bits = sorted(state.items(), key=lambda kv: -kv[1])[:state_cap]
            s = sum(v for _, v in bits)
            state = {k: v / s for k, v in bits}
        if not state:
            break
    return state


def recall_gold(model, state, gold_words):
    """Fraction of the gold words that the state's support contains."""
    if not gold_words:
        return float("nan")
    hit = 0
    for g in gold_words:
        w = model.word_id(g)
        if w is not None and w in state:
            hit += 1
    return hit / len(gold_words)


def mass_gold(model, state, gold_words):
    tot = 0.0
    for g in gold_words:
        w = model.word_id(g)
        if w is not None:
            tot += state.get(w, 0.0)
    return tot
