"""A relational world: entities, relations, facts; a corpus sampled from it; queries.

A world is a directed multi-graph with typed edges: for each entity x and relation r,
degree(x, r) is a tuple of successors.  The corpus states a fraction obs of the facts as
three-word sentences ("x r y .").  The gold answer of a query (x0, r1..rh) is the set
reachable in the *full* world, not in the sampled corpus.
"""
from __future__ import annotations

import random

_ONSET = ["ka", "lo", "mi", "ta", "re", "su", "do", "ne", "vi", "ba", "fe", "gu", "ha", "ji"]
_CODA = ["n", "r", "l", "s", "t", "m", "k", "d", "b"]
_RELS = ["taves", "lomes", "sarek", "bric", "vode", "pule"]

# Syllable combinations that we do not want as entity names (they spell words
# with unwanted meanings); make_entities skips them.
_BANNED = {
    "jihad", "kafir", "haram", "rasul", "caliph", "sharia", "allah", "islam",
    "satan", "nazi", "hitler", "rape", "slave", "kill", "bomb", "terror",
    "nigger", "negro", "faggot", "fag", "dyke", "retard", "whore", "slut",
    "cunt", "chink", "spic", "kike", "gypsy", "paki", "wop", "wetback",
}


def make_entities(n, seed, taken=()):
    rng = random.Random(seed)
    seen = set(taken)
    out = []
    guard = 0
    while len(out) < n and guard < 500000:
        guard += 1
        w = rng.choice(_ONSET) + rng.choice(_ONSET) + rng.choice(_CODA)
        if w not in seen and w not in _BANNED:
            seen.add(w)
            out.append(w)
    if len(out) < n:
        raise ValueError("could not make %d entities" % n)
    return out


def make_world(n_entities=200, n_relations=4, degree=2, seed=0):
    rng = random.Random(seed)
    rels = _RELS[:n_relations]
    ents = make_entities(n_entities, seed + 7919, taken=rels)
    edges = {}
    for x in ents:
        for r in rels:
            pool = [y for y in ents if y != x]
            edges[(x, r)] = tuple(rng.sample(pool, degree))
    return {"entities": ents, "relations": rels, "degree": degree, "edges": edges,
            "n_entities": n_entities, "n_relations": n_relations}


def world_sentences(world):
    sents = []
    for x in world["entities"]:
        for r in world["relations"]:
            for y in world["edges"][(x, r)]:
                sents.append([x, r, y])
    return sents


def corpus_text(world, obs=1.0, seed=0):
    """Return (text, number of facts kept).  obs is the fraction of facts stated."""
    rng = random.Random(seed)
    sents = world_sentences(world)
    rng.shuffle(sents)
    kept = [s for s in sents if rng.random() < obs]
    text = "".join(" ".join(s) + " .\n" for s in kept)
    return text, len(kept)


def reach(world, start, rels):
    cur = {start}
    for r in rels:
        nxt = set()
        for x in cur:
            nxt.update(world["edges"].get((x, r), ()))
        cur = nxt
    return cur


def make_queries(world, n=120, hops=(1, 2, 3), seed=0):
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < 100 * n:
        tries += 1
        h = rng.choice(list(hops))
        start = rng.choice(world["entities"])
        rels = [rng.choice(world["relations"]) for _ in range(h)]
        gold = reach(world, start, rels)
        if gold:
            out.append({"start": start, "rels": rels, "hops": h,
                        "gold": tuple(sorted(gold))})
    return out
