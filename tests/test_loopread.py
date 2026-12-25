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
    assert m.hdr["format"] == 1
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
    build(corpus, out2, vocab_size=200)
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


def test_entity_names_avoid_the_blocklist():
    from loopread.world import _BANNED, make_entities
    ents = make_entities(400, 7919, taken=["taves", "lomes", "sarek", "bric"])
    assert not (set(ents) & _BANNED)
    assert "jihad" not in ents
    assert ents == make_entities(400, 7919, taken=["taves", "lomes", "sarek", "bric"])
