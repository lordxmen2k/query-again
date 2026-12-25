"""The looped read-out: hop a distribution through the read-out with a relation word.

A query is a start id and a list of relation ids.  At hop t every word x in the state
is read out with the context (x, r_t): p(. | x, r_t); the next state is the mixture of
the kept successors weighted by the state.  beam is the number of successors kept per
state word ("the mixing read-out"); state_cap, if set, keeps the best words overall.

The controller replaces the fixed beam with a gate on the read-out's own odds: keep
the top-2 successors only when the runner-up carries at least rho times the top
word's probability.  rho = 0 is the fixed beam 2; rho > 1 is the fixed beam 1, since
no runner-up outweighs the top.  The ratio is scale free: it does not depend on how
much of the distribution the discounting hands to the back-off.  The gate reads
nothing extra: the distribution is already in hand.  A second rule stops the loop
when the read-out's top word is one of the relation words (the prior came back, so
the path is broken).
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


def one_hop_adaptive(model, state, rel_id, rho=0.05, wide=2):
    """The mixing read-out with an odds gate: keep `wide` successors only when the
    runner-up carries at least rho times the top word's probability."""
    nxt = {}
    for x, w in state.items():
        p = model.next_dist((x, rel_id))
        keep = _top(p, wide)
        if len(keep) > 1 and keep[1][1] < rho * keep[0][1]:
            keep = keep[:1]
        for y, py in keep:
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


def loop_controlled(model, start_id, rel_ids, rho=0.05, wide=2, stop_on=None):
    """Loop with the odds-gated beam; maybe stop early on the prior.

    stop_on is a set of word ids (the relation words): if the state's top word after a
    hop is one of them and hops remain, the loop stops there.  Returns
    (state, hops_done).
    """
    state = {int(start_id): 1.0}
    hops = 0
    for r in rel_ids:
        state = one_hop_adaptive(model, state, int(r), rho=rho, wide=wide)
        hops += 1
        if not state:
            break
        if stop_on:
            top = max(state.items(), key=lambda kv: kv[1])[0]
            if top in stop_on and hops < len(rel_ids):
                break
    return state, hops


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
