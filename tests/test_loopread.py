"""Tests for the file model.  Assert what must hold; refuse what must not pass."""
import hashlib
import math
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.model import (BOS, EOS, UNK, FileModel, _count, _k_bi, _k_tri, _vocab_of,
                            build, fit_weights)
from loopread.readout import loop_controlled, one_hop, one_hop_adaptive
from loopread.store import PAGE, Alloc, Pager, _TreeBuilder, tree_get
from loopread.text import split_sentences

TEXT = """
the cat sat on the mat .
the cat ate the fish .
a dog sat on the log .
the dog ate the bone .
the fish swam in the pond .
the cat saw the dog .
a cat saw a dog .
the dog saw the cat .
the cat sat on the log .
the dog sat on the mat .
a fish swam in the pond .
the mat sat on the log .
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    corpus = d / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = d / "toy.loop"
    summary = build(str(corpus), str(out), vocab_size=200, smoothing="interp")
    return {"path": str(out), "summary": summary, "text": TEXT, "dir": d}


@pytest.fixture(scope="module")
def built_disc(tmp_path_factory):
    """The default build: the discounted (Kneser-Ney) read-out."""
    d = tmp_path_factory.mktemp("md")
    corpus = d / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    out = d / "toy.loop"
    summary = build(str(corpus), str(out), vocab_size=200)
    return {"path": str(out), "summary": summary, "text": TEXT, "dir": d}


def _ref_probs(model, text):
    """Brute force the unigram, bigram and trigram counts from the text through the model."""
    sents = split_sentences(text)
    uni, bi, tri = {}, {}, {}
    for s in sents:
        ids = [model.word_id(t) for t in s]
        seq = [BOS] + ids + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            uni[w] = uni.get(w, 0) + 1
            bi.setdefault(seq[i - 1], {})[w] = bi.get(seq[i - 1], {}).get(w, 0) + 1
            if i >= 2:
                tri.setdefault((seq[i - 2], seq[i - 1]), {})[w] = \
                    tri.get((seq[i - 2], seq[i - 1]), {}).get(w, 0) + 1
    return uni, bi, tri


def test_header_and_roundtrip(built):
    m = FileModel(built["path"])
    assert m.hdr["format"] in (1, 2)
    assert m.vocab == built["summary"]["vocab"]
    for w in ["the", "cat", "dog", "mat", "on"]:
        i = m.word_id(w)
        assert i is not None and m.word(i) == w
    assert m.word_id("zebra") is None
    assert m.word(10 ** 6) is None


def test_dictionary_counts_match_the_text(built):
    m = FileModel(built["path"])
    sents = split_sentences(built["text"])
    uni, bi, tri = _ref_probs(m, built["text"])
    # unigram: p1 equals count over tokens; the distribution sums to one
    tot = sum(uni.values())
    assert m.tokens == tot
    p = m.p1_all()
    assert abs(p.sum() - 1.0) < 1e-9
    for w, c in uni.items():
        assert abs(m.p1(w) - c / tot) < 1e-12
    # bigrams and trigrams: the stored successor lists are exact multisets
    for b, d in bi.items():
        got = dict(m.succ(b))
        assert got == d
    for (a, b), d in tri.items():
        got = dict(m.succ(a, b))
        assert got == d
    # an absent context is None, not a plausible word
    assert m.succ(999999) is None
    assert m.succ(999999, 999998) is None
    assert m.succ(next(iter(bi)), 999999) is None


def test_mixture_is_the_documented_one(built):
    m = FileModel(built["path"])
    sents = split_sentences(built["text"])
    uni, bi, tri = _ref_probs(m, built["text"])
    tot = sum(uni.values())
    l3, l2 = m.l3, m.l2
    for s in sents[:4]:
        ids = [m.word_id(t) for t in s]
        seq = [BOS] + ids + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            b = seq[i - 1]
            base = uni.get(w, 0) / tot
            if b in bi:
                d = bi[b]
                pb = l2 * d.get(w, 0) / sum(d.values()) + (1 - l2) * base
            else:
                pb = base
            if i >= 2 and (seq[i - 2], b) in tri:
                d = tri[(seq[i - 2], b)]
                want = l3 * d.get(w, 0) / sum(d.values()) + (1 - l3) * pb
            else:
                want = pb
            assert abs(m.prob(w, seq[max(0, i - 2):i]) - want) < 1e-12
    # next_dist is a probability vector, agrees with prob on every word
    ctx = [m.word_id("the"), m.word_id("cat")]
    v = m.next_dist(ctx)
    assert abs(v.sum() - 1.0) < 1e-9
    for w in range(m.vocab):
        assert abs(v[w] - m.prob(w, ctx)) < 1e-12


def test_reads_are_counted(built):
    m = FileModel(built["path"])
    m.reset()
    m.word_id("cat")
    assert m.reads > 0
    m.reset()
    assert m.reads == 0
    w, r = m.delta(m.word_id, "cat")
    assert r == m.reads and w is not None
    # a fresh pager without a cache pays the same lookup twice
    m.reset()
    m.word_id("cat")
    first = m.reads
    m.reset()
    m.word_id("cat")
    assert m.reads == first
    # a cached pager pays less the second time
    mc = FileModel(built["path"], cache=64)
    mc.reset()
    mc.word_id("cat")
    r1 = mc.reads
    mc.word_id("cat")
    assert mc.reads == r1 and mc.pager.hits >= 1


def test_build_is_deterministic(built):
    corpus = os.path.join(built["dir"], "corpus.txt")
    out2 = os.path.join(built["dir"], "toy2.loop")
    build(corpus, out2, vocab_size=200, smoothing="interp")
    h1 = hashlib.sha256(open(built["path"], "rb").read()).hexdigest()
    h2 = hashlib.sha256(open(out2, "rb").read()).hexdigest()
    assert h1 == h2
    m1, m2 = FileModel(built["path"]), FileModel(out2)
    for t in ["the", "cat", "sat"]:
        i = m1.word_id(t)
        assert m2.word_id(t) == i
    assert m1.succ(m1.word_id("the"), m1.word_id("cat")) == m2.succ(m2.word_id("the"), m2.word_id("cat"))


def test_weights_fit_and_improve(built):
    m = FileModel(built["path"])
    assert 0.0 < m.l3 < 1.0 and 0.0 < m.l2 < 1.0
    sents = split_sentences(built["text"])
    nats, ntok = m.score_sentences(sents)
    m_unif = FileModel(built["path"])
    m_unif.l3, m_unif.l2 = 0.0, 0.0
    nats0, _ = m_unif.score_sentences(sents)
    assert ntok == m.tokens
    assert nats / ntok <= nats0 / ntok + 1e-9  # fitted mixture is at least the unigram
    assert math.exp(nats / ntok) < 20.0


def test_generation_is_seeded_and_in_vocab(built):
    m = FileModel(built["path"])
    a = m.generate(["the"], n=12, seed=7)
    b = m.generate(["the"], n=12, seed=7)
    c = m.generate(["the"], n=12, seed=8)
    assert a == b and a != c
    assert len(a) == 12
    assert all(0 <= w < m.vocab for w in a)
    # top-1 generation is deterministic and is the argmax of the read-out
    top = m.top_k([m.word_id("the"), m.word_id("cat")], k=1)[0][0]
    assert top == m.word_id("sat")   # "the cat sat" occurs twice; the others once


def test_tree_handles_many_keys_and_long_values(tmp_path):
    keys = [b"k%07d" % i for i in range(4000)]
    vals = {}
    for i, k in enumerate(keys):
        # every 10th value is longer than INLINE, forcing a page chain
        v = (b"x" * (400 if i % 10 == 0 else 5)) + struct.pack(">I", i)
        vals[k] = v
    alloc = Alloc(PAGE)
    root = _TreeBuilder(alloc).build(sorted(vals.items()))
    path = tmp_path / "t.tree"
    alloc.to_file(str(path), {"root": root})
    with Pager(str(path)) as pg:
        pg.read(0)
        for k in keys:
            assert tree_get(pg, root, k) == vals[k]
        for k in [b"k0000000x", b"a", b"z" * 20]:
            assert tree_get(pg, root, k) is None
        pg.reset()
        tree_get(pg, root, keys[2000])
        r1 = pg.reads
        assert 2 <= r1 <= 6           # root, internal level, leaf; value inline
        pg.reset()
        tree_get(pg, root, keys[2000])
        assert pg.reads == r1         # the same lookup costs the same pages


def test_a_value_longer_than_a_page_round_trips(tmp_path):
    alloc = Alloc(PAGE)
    blob = bytes(range(256)) * 40  # 10 KiB, three chain pages
    root = _TreeBuilder(alloc).build([(b"a", blob), (b"b", b"short")])
    path = tmp_path / "big.tree"
    alloc.to_file(str(path), {"root": root})
    with Pager(str(path)) as pg:
        pg.read(0)
        assert tree_get(pg, root, b"a") == blob
        assert tree_get(pg, root, b"b") == b"short"


def test_the_default_build_is_discounted(built_disc):
    m = FileModel(built_disc["path"])
    assert m.smoothing == "disc"
    assert 0.0 < m.d2 < 1.0 and 0.0 < m.d3 < 1.0
    assert built_disc["summary"]["smoothing"] == "disc"


def test_discounted_readout_matches_the_formula(built_disc):
    """Every probability is the discounted formula recomputed from the counts."""
    m = FileModel(built_disc["path"])
    uni, bi, tri = _ref_probs(m, built_disc["text"])
    cont = {}
    for b, d in bi.items():
        for w in d:
            cont[w] = cont.get(w, 0) + 1
    ctot = sum(cont.values())
    assert ctot == int(m.hdr["cont_total"]) == sum(len(d) for d in bi.values())

    def stats(d, w):
        return sum(d.values()), len(d), d.get(w, 0)

    for s in split_sentences(built_disc["text"])[:4]:
        ids = [m.word_id(t) for t in s]
        seq = [BOS] + ids + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            b = seq[i - 1]
            p1 = cont.get(w, 0) / ctot
            if b in bi:
                tot, n, cnt = stats(bi[b], w)
                pb = max(cnt - m.d2, 0.0) / tot + (m.d2 * n / tot) * p1
            else:
                pb = p1
            if i >= 2 and (seq[i - 2], b) in tri:
                tot, n, cnt = stats(tri[(seq[i - 2], b)], w)
                want = max(cnt - m.d3, 0.0) / tot + (m.d3 * n / tot) * pb
            else:
                want = pb
            assert abs(m.prob(w, seq[max(0, i - 2):i]) - want) < 1e-12
    # the read-out is a distribution for every context, seen or not
    for ctx in ([], [m.word_id("the")], [m.word_id("the"), m.word_id("cat")],
                [m.word_id("cat"), m.word_id("sat")], [m.word_id("pond"), m.word_id("cat")]):
        v = m.next_dist(ctx)
        assert abs(v.sum() - 1.0) < 1e-9
        for w in range(m.vocab):
            assert abs(v[w] - m.prob(w, ctx)) < 1e-12
    # an unseen context falls back on the lower order, not on nothing
    assert m.word_id("zebra") is None and m.succ(999999) is None
    v = m.next_dist([999999])
    p1c = m.p1c_all()
    assert np.allclose(v, p1c)


def test_the_unk_marker_is_the_unk_token(tmp_path):
    assert split_sentences("a <unk> b .") == [["a", "<unk>", "b"]]
    assert split_sentences("<unk> heard <unk> .") == [["<unk>", "heard", "<unk>"]]
    corpus = tmp_path / "u.txt"
    corpus.write_text("the <unk> sat .\nthe cat sat .\n<unk> sat on the mat .\n", encoding="utf-8")
    out = tmp_path / "u.loop"
    build(str(corpus), str(out), vocab_size=50)
    m = FileModel(str(out))
    assert m.word_id("<unk>") == UNK
    assert m.word_id("unk") is None           # the marker never becomes the word "unk"
    assert m.word_id("cat") is not None
    nats, ntok = m.score_sentences([["the", "<unk>", "sat"]])
    assert ntok == 4 and np.isfinite(nats)


def test_the_gate_narrows_only_on_a_confident_readout(built_disc):
    m = FileModel(built_disc["path"])
    x, r = m.word_id("the"), m.word_id("cat")
    wide = one_hop_adaptive(m, {x: 1.0}, r, rho=0.0)      # rho = 0: always keep two
    assert len(wide) == 2
    single = one_hop_adaptive(m, {x: 1.0}, r, rho=2.0)    # rho > 1: never keep two
    assert len(single) == 1
    best = max(wide.items(), key=lambda kv: kv[1])[0]
    assert list(single) == [best]        # the gate keeps the read-out's own top-1
    assert abs(sum(wide.values()) - 1.0) < 1e-12
    assert abs(list(single.values())[0] - 1.0) < 1e-12
    assert len(one_hop(m, {x: 1.0}, r, beam=2)) == 2


def test_controlled_loop_stops_early_on_the_prior():
    class Priors:
        """A fake read-out: context (x, r) returns a fixed distribution."""
        def __init__(self, table):
            self.table = table

        def next_dist(self, ctx):
            v = np.zeros(8)
            for w, p in self.table.get(tuple(ctx), {}).items():
                v[w] = p
            return v

    a, r, b, gold = 3, 4, 5, 6
    m = Priors({(a, r): {b: 1.0}, (b, r): {r: 0.9, gold: 0.1},
                (r, r): {a: 1.0}, (gold, r): {a: 1.0}})
    # hop 2's top word is the relation word r with p=0.9: the gate narrows to it and
    # the stop rule spends no third hop
    state, hops = loop_controlled(m, a, [r, r, r], rho=0.5, wide=2, stop_on={r})
    assert hops == 2 and state == {r: 1.0}
    # without the stop rule the loop pays the third hop and gets a elsewhere
    state2, hops2 = loop_controlled(m, a, [r, r, r], rho=0.5, wide=2, stop_on=None)
    assert hops2 == 3 and list(state2) == [a]
    # a tie keeps both words; a runner-up far below the top keeps only one
    m2 = Priors({(a, r): {b: 0.5, gold: 0.5}, (b, r): {a: 0.5, gold: 0.5}})
    state3, hops3 = loop_controlled(m2, a, [r], rho=0.5, wide=2)
    assert hops3 == 1 and len(state3) == 2
    g = Priors({(a, r): {b: 0.9, gold: 0.1}, (b, r): {a: 0.5, gold: 0.5}})
    assert len(one_hop_adaptive(g, {a: 1.0}, r, rho=0.5)) == 1   # 0.1/0.9 < 0.5
    assert len(one_hop_adaptive(g, {b: 1.0}, r, rho=0.5)) == 2   # the tie stays
    assert len(one_hop_adaptive(g, {b: 1.0}, r, rho=1.5)) == 1   # rho > 1: always one


@pytest.fixture(scope="module")
def world_model(tmp_path_factory):
    """A small world with every fact stated: the loop must compose there."""
    from loopread.world import corpus_text, make_world
    world = make_world(24, 2, 2, seed=11)
    text, nf = corpus_text(world, obs=1.0, seed=12)
    d = tmp_path_factory.mktemp("wm")
    corpus = d / "w.txt"
    corpus.write_text(text, encoding="utf-8")
    out = d / "w.loop"
    build(str(corpus), str(out), vocab_size=200)
    return {"path": str(out), "world": world, "facts": nf}


def test_inference_next_words_and_reads(built_disc):
    from loopread.infer import Inference
    inf = Inference(built_disc["path"])
    r = inf.next_words("the cat", k=3)
    assert r["context"] == ["the", "cat"] and r["unknown"] == []
    assert r["top"][0][0] == "sat"           # "the cat sat" occurs twice
    assert all(0.0 <= p <= 1.0 for _, p in r["top"])
    assert r["reads"] > 0 and r["hits"] >= 0
    # the read-out is a distribution over the whole vocabulary
    p = inf.model.next_dist([inf.model.word_id("the"), inf.model.word_id("cat")])
    assert abs(p.sum() - 1.0) < 1e-9
    # deterministic: a fresh engine gives the same answer and the same reads
    r2 = Inference(built_disc["path"]).next_words("the cat", k=3)
    assert r2["top"] == r["top"] and r2["reads"] == r["reads"]
    # a context word the dictionary does not hold is reported, not guessed
    ru = inf.next_words("zebra", k=2)
    assert ru["unknown"] == ["zebra"] and len(ru["top"]) == 2
    # a cache hit is a hit, not a read
    inf2 = Inference(built_disc["path"], cache=256)
    first = inf2.next_words("the cat", k=1)["reads"]
    again = inf2.next_words("the cat", k=1)["reads"]
    assert again <= first
    cold = Inference(built_disc["path"], cache=0)
    cold.next_words("the cat", k=1)
    c1, c2 = cold.reads, 0
    cold.reset()
    cold.next_words("the cat", k=1)
    assert cold.reads == c1 and cold.pager.hits == c2


def test_inference_ask_composes_and_abstains(world_model):
    from loopread.infer import Inference
    from loopread.world import make_queries
    inf = Inference(world_model["path"])
    qs = make_queries(world_model["world"], 8, (2,), seed=13)
    for q in qs:
        r = inf.ask(q["start"], q["rels"], beam=2, top=8)
        assert not r["abstained"]
        assert r["hops"] == 2 and len(r["trace"]) == 2
        # warm queries are served from the pager cache: reads + hits is the work
        assert r["reads"] + r["hits"] > 0
        assert r["reads"] == r["trace"][-1]["reads"]
        words = [w for w, _ in r["answer"]]
        assert set(q["gold"]) <= set(words)   # every fact stated, beam 2: recall 1.0
        assert 0.0 < r["confidence"] <= 1.0
    # the abstention is an answer: no word, no guess
    ab = inf.ask("notaword", ["taves"])
    assert ab["abstained"] and ab["answer"] is None and ab["reads"] + ab["hits"] > 0
    ab2 = inf.ask(qs[0]["start"], ["notaword"])
    assert ab2["abstained"] and ab2["answer"] is None
    # the controller options run and keep the gold set
    r = inf.ask(qs[0]["start"], qs[0]["rels"], beam=2, rho=0.0, stop=True, top=8)
    assert set(qs[0]["gold"]) <= set(w for w, _ in r["answer"])
    # a query with no relation hops returns the start word itself
    z = inf.ask(qs[0]["start"], [], top=3)
    assert z["hops"] == 0 and z["answer"][0][0] == qs[0]["start"]


def test_inference_score_explain_and_complete(built_disc):
    from loopread.infer import Inference
    inf = Inference(built_disc["path"])
    s = inf.score("the cat sat on the mat")
    assert s["words"] == 6 and s["tokens"] == 7
    assert s["reads"] > 0 and s["ppl"] >= 1.0
    ex = inf.explain("the cat sat on the mat")
    assert ex["tokens"] == 7
    assert sum(v["n"] for v in ex["by_order"].values()) == 7
    assert sum(v["nats"] for v in ex["by_order"].values()) == pytest.approx(
        s["nats"], rel=1e-9)
    a = inf.complete("the cat", n=8, seed=7, top_k=20)
    b = Inference(built_disc["path"]).complete("the cat", n=8, seed=7, top_k=20)
    assert a["tokens"] == b["tokens"]
    assert len(a["tokens"]) == 2 + 8 and a["n"] == 8
    assert a["reads"] + a["hits"] > 0
    assert all(isinstance(w, str) for w in a["tokens"])
    c = inf.complete("the cat", n=8, seed=8, top_k=20)
    assert c["tokens"] != a["tokens"]


def test_query_cli_speaks_prose_and_json(built_disc):
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def run(*args, stdin=None):
        return subprocess.run([sys.executable, "-m", "loopread.query", built_disc["path"],
                               "--json"] + list(args), cwd=root, input=stdin,
                              capture_output=True, text=True)

    p = run("next", "the", "cat", "-k", "2")
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r["top"][0][0] == "sat" and r["reads"] > 0
    r2 = json.loads(run("ask", "notaword", "sarek").stdout)
    assert r2["abstained"] is True and r2["answer"] is None
    r3 = json.loads(run("score", "the", "cat", "sat").stdout)
    assert r3["tokens"] == 4 and r3["ppl"] >= 1.0
    r4 = json.loads(run("complete", "the", "cat", "-n", "4", "--seed", "3").stdout)
    assert r4["n"] == 4 and len(r4["tokens"]) == 6
    r5 = json.loads(run("explain", "the", "cat", "sat").stdout)
    assert r5["tokens"] == 4 and r5["reads"] > 0
    r6 = json.loads(run("info").stdout)
    assert r6["smoothing"] == "disc" and r6["format"] == 2 and r6["vocab"] >= 10
    # interactive: one command per line, one JSON object per line
    pi = run("--interactive", stdin="next the cat -k 1\ninfo\n")
    lines = [x for x in pi.stdout.strip().split("\n") if x]
    assert len(lines) == 2
    assert json.loads(lines[0])["top"][0][0] == "sat"
    assert json.loads(lines[1])["vocab"] == r6["vocab"]
    # prose mode prints sentences, not JSON
    pp = subprocess.run([sys.executable, "-m", "loopread.query", built_disc["path"],
                         "ask", "the", "cat"], cwd=root, capture_output=True, text=True)
    assert pp.returncode == 0 and pp.stdout.startswith("start: the")


def test_entity_names_avoid_the_blocklist():
    from loopread.world import _BANNED, make_entities
    ents = make_entities(400, 7919, taken=["taves", "lomes", "sarek", "bric"])
    assert not (set(ents) & _BANNED)
    assert "jihad" not in ents
    assert ents == make_entities(400, 7919, taken=["taves", "lomes", "sarek", "bric"])
