"""Read a knowledge graph as relational tables: FB15k-237 loader and path queries.

The synthetic worlds of loopread.world are graphs with a fixed degree; a real
knowledge graph is heavy-tailed.  This module loads FB15k-237 (Toutanova & Chen's
filtered set of Bordes et al.) as integer triples and turns it into the same shape
the worlds have: a *world* (the full graph) and a *corpus* (a seeded fraction obs of
its triples, written as sentences e<id> r<id> e<id> . for loopread.model.build).

Queries are sampled as random walks in the full graph: a start entity, h edges
followed uniformly, and the query is (start, relation chain) with the gold answer
the whole set the *full* graph reaches under that chain.  On a real graph the gold
sets are multi-valued (out-degree mean 21, max 1,518), so recall@beam is bounded by
beam / |gold| -- the synthetic worlds, with degree two, are the singleton case.

    n_entities, n_relations, triples = load_fb15k()
    text = corpus_text(triples, obs=0.8, seed=11)
    queries = sample_path_queries(triples, 300, (1, 2, 3), seed=7)
"""
from __future__ import annotations

import os
import random
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(ROOT, "data", "fb15k237")


def _read_dict(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                out[parts[1]] = int(parts[0])
    return out


def load_fb15k(root=None):
    """Return (n_entities, n_relations, triples) with int ids; triples is a set."""
    d = root or DEFAULT_DIR
    ent = _read_dict(os.path.join(d, "entities.dict"))
    rel = _read_dict(os.path.join(d, "relations.dict"))
    triples = set()
    for name in ("train.txt", "valid.txt", "test.txt"):
        path = os.path.join(d, name)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 3 and p[0] in ent and p[2] in ent and p[1] in rel:
                    triples.add((ent[p[0]], rel[p[1]], ent[p[2]]))
    return len(ent), len(rel), triples


def corpus_rows(triples, obs=1.0, seed=0):
    """The facts stated in a corpus at observation level obs (seeded)."""
    rng = random.Random(seed)
    rows = [t for t in sorted(triples) if (obs >= 1.0 or rng.random() < obs)]
    rng.shuffle(rows)
    return rows


def corpus_text(triples, obs=1.0, seed=0):
    rows = corpus_rows(triples, obs=obs, seed=seed)
    return "".join("e%d r%d e%d .\n" % (h, r, t) for h, r, t in rows)


def adjacency(triples):
    """(out edges per entity, edges per (entity, relation))."""
    out_adj = defaultdict(list)
    adj = defaultdict(list)
    for h, r, t in triples:
        out_adj[h].append((r, t))
        adj[(h, r)].append(t)
    return out_adj, adj


def reach(adj, start, rels):
    cur = {start}
    for r in rels:
        nxt = set()
        for a in cur:
            nxt.update(adj.get((a, r), ()))
        cur = nxt
    return cur


def sample_path_queries(triples, nq, hops=(1, 2, 3), seed=7):
    """nq queries per hop, sampled as random walks in the full graph."""
    out_adj, adj = adjacency(triples)
    starts = sorted(out_adj)
    queries = []
    for hop in hops:
        rng = random.Random(seed + 101 * hop)
        seen = set()
        k = 0
        guard = 0
        while k < nq and guard < 2000 * nq:
            guard += 1
            x = rng.choice(starts)
            cur, chain, ok = x, [], True
            for _ in range(hop):
                if cur not in out_adj:
                    ok = False
                    break
                r, cur = rng.choice(out_adj[cur])
                chain.append(r)
            if not ok:
                continue
            key = (x, tuple(chain))
            if key in seen:
                continue
            seen.add(key)
            gold = reach(adj, x, chain)
            if not gold:
                continue
            queries.append({"start": "e%d" % x, "rels": ["r%d" % r for r in chain],
                            "hops": hop, "gold": tuple(sorted("e%d" % y for y in gold))})
            k += 1
    return queries
