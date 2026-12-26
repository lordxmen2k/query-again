"""The learned read-out (loopread.nn): file format, interface and page accounting."""
from __future__ import annotations

import numpy as np

from loopread.nn import BOS, EOS, UNK, NeuralModel, build_nn_file


def tiny(tmp_path, V=13, D=8, L=1, H=2, C=6, seed=0):
    rng = np.random.default_rng(seed)
    tensors = {
        "wte": rng.normal(0, 0.3, (V, D)).astype(np.float32),
        "wpe": rng.normal(0, 0.3, (C, D)).astype(np.float32),
        "ln_f.g": np.ones(D, dtype=np.float32), "ln_f.b": np.zeros(D, dtype=np.float32),
    }
    for i in range(L):
        tensors.update({
            "h%d.ln1.g" % i: np.ones(D, dtype=np.float32),
            "h%d.ln1.b" % i: np.zeros(D, dtype=np.float32),
            "h%d.attn_w" % i: rng.normal(0, 0.2, (3 * D, D)).astype(np.float32),
            "h%d.proj_w" % i: rng.normal(0, 0.2, (D, D)).astype(np.float32),
            "h%d.ln2.g" % i: np.ones(D, dtype=np.float32),
            "h%d.ln2.b" % i: np.zeros(D, dtype=np.float32),
            "h%d.fc_w" % i: rng.normal(0, 0.2, (4 * D, D)).astype(np.float32),
            "h%d.mlp_w" % i: rng.normal(0, 0.2, (D, 4 * D)).astype(np.float32),
        })
    words = ["<unk>", "<bos>", "<eos>"] + ["w%d" % i for i in range(V - 3)]
    cfg = {"d_model": D, "n_layer": L, "n_head": H, "ctx": C, "vocab": V}
    path = str(tmp_path / "tiny.nn")
    info = build_nn_file(tensors, words, cfg, path)
    return path, info, V, C


def test_file_layout_and_vocab(tmp_path):
    path, info, V, C = tiny(tmp_path)
    m = NeuralModel(path)
    assert m.vocab == V and len(m.words) == V
    assert m.word_id("w3") == 6 and m.word(2) == "<eos>"
    assert m.word_id("nope") is None
    assert info["pages"] == m.n_pages
    assert info["bytes"] == info["pages"] * 4096


def test_logits_and_distribution(tmp_path):
    path, info, V, C = tiny(tmp_path)
    m = NeuralModel(path)
    lg = m.logits([BOS, 4, 5])
    assert lg.shape == (3, V) and np.isfinite(lg).all()
    p = m.next_dist((4, 5))
    assert p.shape == (V,)
    assert abs(p.sum() - 1.0) < 1e-9 and (p >= 0).all()
    # deterministic
    assert np.array_equal(p, m.next_dist((4, 5)))
    # causal: position 1 does not depend on later tokens
    a = m.logits([BOS, 4, 5, 6])[1]
    b = m.logits([BOS, 4, 9, 7])[1]
    assert np.allclose(a, b, atol=1e-5)


def test_reads_are_counted_and_cache_works(tmp_path):
    path, info, V, C = tiny(tmp_path)
    cold = NeuralModel(path, cache=0)
    cold.reset()
    cold.next_dist((4,))
    r1 = cold.reads
    cold.next_dist((4,))
    assert r1 > 0 and cold.reads == 2 * r1       # no cache: every call reads
    warm = NeuralModel(path, cache=4096)
    warm.reset()
    warm.next_dist((4,))
    r0 = warm.reads
    warm.next_dist((4,))
    assert r0 > 0 and warm.reads == r0           # resident: second call is free


def test_score_sentences_counts_eos(tmp_path):
    path, info, V, C = tiny(tmp_path)
    m = NeuralModel(path)
    sents = [["w3", "w4"], ["w5"]]
    nats, ntok = m.score_sentences(sents)
    assert ntok == 3 + 2                          # len(sent)+1 each (EOS)
    assert nats > 0
    # the same text through one long sentence costs the same tokens
    nats2, ntok2 = m.score_sentences([["w3", "w4", "w5"]])
    assert ntok2 == 4
