"""An explicit index for a learned read-out: a kNN datastore over context states.

kNN-LM (Khandelwal et al., 2020) reads a distribution from a datastore of
(representation, next token) pairs instead of only from the softmax.  Here the
datastore is a paged file, so the retrieval costs the same page reads as every
other read-out in this repository:

    page 0        b"LOOPKN01" | u32 json_len | header JSON
    centre pages  float16 [nlist, dim]      k-means centres of the keys
    directory     JSON: [{page, n}, ...]    one entry per inverted list
    list block    keys float16 [n, dim] then values int32 [n], in pages

The keys are unit vectors (cosine similarity), so searching one probe is a matrix
product.  An IVF search reads the centre pages and the pages of the nprobe lists it
probes; with cache=0 every one of those pages is charged, with a large cache they
are free after the first call.

    idx = KnnIndex("data/wt103_1m_knn.knn", cache=256)
    ids, sims = idx.search(q, k=8, nprobe=4)
"""
from __future__ import annotations

import json
import struct

import numpy as np

from .store import PAGE, Pager

MAGIC = b"LOOPKN01"


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def build_knn_file(keys, vals, out_path, nlist=256, iters=8, seed=0, page=PAGE):
    """Cluster keys into nlist inverted lists and write one paged index file."""
    K = _unit(keys)
    V = np.asarray(vals, dtype="<i4")
    N, d = K.shape
    if len(V) != N:
        raise ValueError("keys and vals differ in length")
    nlist = min(int(nlist), N)
    rng = np.random.default_rng(seed)
    C = K[rng.choice(N, size=nlist, replace=False)].copy()
    for _ in range(iters):
        a = (K @ C.T).argmax(1)
        for j in range(nlist):
            m = a == j
            if m.any():
                C[j] = K[m].mean(0)
        C = _unit(C)
    a = (K @ C.T).argmax(1)
    order = np.argsort(a, kind="stable")
    counts = np.bincount(a, minlength=nlist)
    # layout: header page, centre pages, directory pages, then lists
    cbytes = nlist * d * 2
    cpages = max(1, (cbytes + page - 1) // page)
    dir_entries = []
    dir_pages_needed = 1
    cur = 1 + cpages + dir_pages_needed
    # iterate until the directory fits in the pages reserved
    while True:
        cur = 1 + cpages + dir_pages_needed
        entries = []
        for j in range(nlist):
            n = int(counts[j])
            kp = max(1, (n * d * 2 + page - 1) // page) if n else 0
            entries.append({"page": cur, "n": n})
            cur += kp + (max(1, (n * 4 + page - 1) // page) if n else 0)
        blob = json.dumps(entries).encode("utf-8")
        need = max(1, (len(blob) + page - 1) // page)
        if need <= dir_pages_needed:
            break
        dir_pages_needed = need
    hdr = {"format": "LOOPKN01", "dim": int(d), "n": int(N), "nlist": int(nlist),
           "centre_page": 1, "centre_pages": int(cpages),
           "dir_page": 1 + cpages, "dir_pages": int(dir_pages_needed),
           "pages": int(cur)}
    hb = json.dumps(hdr).encode("utf-8")
    if len(hb) + 12 > page:
        raise ValueError("header does not fit one page")
    with open(out_path, "wb") as f:
        head = MAGIC + struct.pack("<I", len(hb)) + hb
        f.write(head + b"\x00" * (page - len(head)))
        cb = C.astype("<f2").tobytes()
        f.write(cb + b"\x00" * (cpages * page - len(cb)))
        f.write(blob + b"\x00" * (dir_pages_needed * page - len(blob)))
        pos = 0
        for j in range(nlist):
            n = int(counts[j])
            idx = order[pos:pos + n]
            pos += n
            if not n:
                continue
            kb = K[idx].astype("<f2").tobytes()
            f.write(kb + b"\x00" * (max(1, (n * d * 2 + page - 1) // page) * page - len(kb)))
            vb = V[idx].astype("<i4").tobytes()
            f.write(vb + b"\x00" * (max(1, (n * 4 + page - 1) // page) * page - len(vb)))
    return {"pages": int(cur), "bytes": int(cur) * page, "dim": int(d), "n": int(N),
            "nlist": int(nlist), "lists": [int(c) for c in counts]}


class KnnIndex:
    """Read side of one .knn file: IVF search with every page counted."""

    def __init__(self, path, cache=0):
        self.path = path
        self.pager = Pager(path, cache=cache)
        self.page = self.pager.page
        p0 = self.pager.read(0)
        if p0[:8] != MAGIC:
            raise ValueError("%s is not a .knn file" % path)
        n = struct.unpack_from("<I", p0, 8)[0]
        self.hdr = json.loads(p0[12:12 + n].decode("utf-8"))
        self.dim = int(self.hdr["dim"])
        self.n = int(self.hdr["n"])
        self.nlist = int(self.hdr["nlist"])
        vb = bytearray()
        cur = int(self.hdr["dir_page"])
        while True:
            vb += self.pager.read(cur)
            cur += 1
            try:
                self.dir = json.loads(vb.rstrip(b"\x00").decode("utf-8"))
                break
            except (ValueError, UnicodeDecodeError):
                if cur > int(self.hdr["dir_page"]) + int(self.hdr["dir_pages"]):
                    raise
        self.load_reads = self.pager.reads

    @property
    def reads(self):
        return self.pager.reads

    def reset(self):
        self.pager.reset()

    def _pages(self, start, nbytes):
        n = max(1, (nbytes + self.page - 1) // self.page)
        buf = bytearray()
        for k in range(n):
            buf += self.pager.read(start + k)
        return bytes(buf[:nbytes])

    def search(self, q, k=8, nprobe=4):
        """(word ids, cosine similarities) of the k nearest keys; reads are counted."""
        q = _unit(q)
        C = np.frombuffer(self._pages(int(self.hdr["centre_page"]),
                                      self.nlist * self.dim * 2), dtype="<f2")
        C = C.astype(np.float32).reshape(self.nlist, self.dim)
        sims = C @ q
        probe = np.argsort(-sims)[:min(nprobe, self.nlist)]
        best_s, best_v = [], []
        for j in probe:
            ent = self.dir[int(j)]
            n = ent["n"]
            if not n:
                continue
            kb = self._pages(ent["page"], n * self.dim * 2)
            keys = np.frombuffer(kb, dtype="<f2").astype(np.float32).reshape(n, self.dim)
            kp = max(1, (n * self.dim * 2 + self.page - 1) // self.page)
            vb = self._pages(ent["page"] + kp, n * 4)
            vals = np.frombuffer(vb, dtype="<i4")
            s = keys @ q
            best_s.append(s)
            best_v.append(vals)
        if not best_s:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        s = np.concatenate(best_s)
        v = np.concatenate(best_v)
        kk = min(k, len(s))
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return v[top].astype(np.int64), s[top].astype(np.float32)
