"""The explicit index (loopread.knn): build, search, and the page accounting."""
from __future__ import annotations

import numpy as np

from loopread.knn import KnnIndex, build_knn_file


def make_index(tmp_path, N=600, d=8, nlist=16, seed=0):
    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(N, d)).astype(np.float32)
    vals = rng.integers(0, 50, size=N).astype(np.int32)
    path = str(tmp_path / "i.knn")
    info = build_knn_file(keys, vals, path, nlist=nlist, iters=5, seed=seed)
    return path, info, keys, vals


def test_build_and_header(tmp_path):
    path, info, keys, vals = make_index(tmp_path)
    idx = KnnIndex(path)
    assert idx.dim == keys.shape[1] and idx.n == len(keys) and idx.nlist == 16
    assert sum(info["lists"]) == len(keys)
    assert info["pages"] == idx.hdr["pages"]


def test_search_finds_self_and_counts_reads(tmp_path):
    path, info, keys, vals = make_index(tmp_path)
    idx = KnnIndex(path, cache=0)
    idx.reset()
    ids, sims = idx.search(keys[3], k=3, nprobe=8)
    assert len(ids) == 3 and sims[0] > 0.99
    assert ids[0] == vals[3]                       # the nearest key is itself
    r1 = idx.reads
    idx.search(keys[3], k=3, nprobe=8)
    assert idx.reads == 2 * r1
    warm = KnnIndex(path, cache=4096)
    warm.reset()
    warm.search(keys[3], k=3, nprobe=8)
    r0 = warm.reads
    warm.search(keys[3], k=3, nprobe=8)
    assert warm.reads == r0 and r0 > 0
