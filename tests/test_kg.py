"""loopread.kg: a small knowledge graph read as relational tables."""
from __future__ import annotations

import os

from loopread import kg
from loopread.text import split_sentences


def make_kg(root, ents=6, rels=2):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "entities.dict"), "w") as f:
        for i in range(ents):
            f.write("%d\t/m/e%d\n" % (i, i))
    with open(os.path.join(root, "relations.dict"), "w") as f:
        for i in range(rels):
            f.write("%d\t/r%d\n" % (i, i))
    triples = []
    for i in range(ents):
        triples.append((i, 0, (i + 1) % ents))
        triples.append((i, 1, (i + 2) % ents))
    with open(os.path.join(root, "train.txt"), "w") as f:
        for h, r, t in triples[: ents * 2 - 1]:
            f.write("/m/e%d\t/r%d\t/m/e%d\n" % (h, r, t))
    with open(os.path.join(root, "valid.txt"), "w") as f:
        h, r, t = triples[-1]
        f.write("/m/e%d\t/r%d\t/m/e%d\n" % (h, r, t))
    with open(os.path.join(root, "test.txt"), "w") as f:
        pass
    return triples


def test_load_and_corpus(tmp_path):
    root = str(tmp_path / "kg")
    make_kg(root)
    n_ent, n_rel, triples = kg.load_fb15k(root)
    assert n_ent == 6 and n_rel == 2 and len(triples) == 12
    text = kg.corpus_text(triples, obs=1.0)
    sents = split_sentences(text)
    assert len(sents) == 12
    assert all(len(s) == 3 and s[0].startswith("e") and s[1].startswith("r") for s in sents)
    half = kg.corpus_rows(triples, obs=0.5, seed=1)
    assert 0 < len(half) < 12


def test_reach_and_queries(tmp_path):
    root = str(tmp_path / "kg")
    make_kg(root)
    _, _, triples = kg.load_fb15k(root)
    out_adj, adj = kg.adjacency(triples)
    assert kg.reach(adj, 0, [0]) == {1}
    assert kg.reach(adj, 0, [0, 0]) == {2}
    qs = kg.sample_path_queries(triples, 5, hops=(1, 2), seed=3)
    byh = {}
    for q in qs:
        byh.setdefault(q["hops"], []).append(q)
        assert q["gold"] and q["start"].startswith("e") and all(r.startswith("r") for r in q["rels"])
        # every gold word is reachable under the chain in the full graph
        s = int(q["start"][1:])
        got = kg.reach(adj, s, [int(r[1:]) for r in q["rels"]])
        assert set(q["gold"]) == {"e%d" % y for y in got}
    assert len(byh[1]) == 5 and len(byh[2]) == 5
