"""A file-bound language model: dictionary, association table, a B-tree in one file.

Build: one pass over a corpus counts unigrams, bigrams and trigrams; the dictionary
(word -> id), the inverse table (id -> word) and the association table (context ->
successor counts) go into one file as three bulk-loaded B+trees; the unigram counts
are a dense page array.  Read: every lookup goes through the counting pager.

The read-out is the next-word distribution

    p(w | a, b) = L3 * p3(w | a, b) + (1 - L3) * [L2 * p2(w | b) + (1 - L2) * p1(w)]

where p3 and p2 are the normalised successor counts and p1 is the unigram frequency.
If a context has no key the lower order carries the mass (a missing trigram key means
p3 is absent, not zero).
"""
from __future__ import annotations

import math
import random
import struct
from collections import Counter

import numpy as np

from .store import PAGE, Alloc, Pager, _TreeBuilder, read_header, tree_get
from .text import read_sentences

UNK, BOS, EOS = 0, 1, 2
SPECIALS = ["<unk>", "<bos>", "<eos>"]

_BITS = 20
_MASK = (1 << _BITS) - 1


def _k_bi(b):
    return b"\x01" + struct.pack(">I", b)


def _k_tri(a, b):
    return b"\x02" + struct.pack(">II", a, b)


def _pack_counts(pairs):
    parts = [struct.pack(">I", len(pairs))]
    for w, c in pairs:
        parts.append(struct.pack(">II", w, c))
    return b"".join(parts)


def _unpack_counts(bs):
    n = struct.unpack_from(">I", bs, 0)[0]
    out = []
    off = 4
    for _ in range(n):
        w, c = struct.unpack_from(">II", bs, off)
        out.append((w, c))
        off += 8
    return out


def _vocab_of(sents, vocab_size):
    counts = Counter()
    for s in sents:
        counts.update(s)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if vocab_size is not None:
        ranked = ranked[: max(0, vocab_size - len(SPECIALS))]
    words = list(SPECIALS) + [w for w, _ in ranked]
    return words, {w: i for i, w in enumerate(words)}


def _count(sents, wid):
    uni = Counter()
    bi = Counter()
    tri = Counter()
    for s in sents:
        ids = [wid.get(t, UNK) for t in s]
        seq = [BOS] + ids + [EOS]
        n = len(seq)
        for i in range(1, n):
            w = seq[i]
            uni[w] += 1
            b = seq[i - 1]
            bi[(b << _BITS) | w] += 1
            if i >= 2:
                a = seq[i - 2]
                tri[(a << (2 * _BITS)) | (b << _BITS) | w] += 1
    return uni, bi, tri


def _dev_probs(sents, wid, uni, bi, tri, n_uni):
    """Per-token (p3, has3, p2, has2, p1) on a dev fold, for fitting the weights."""
    p3, h3, p2, h2, p1 = [], [], [], [], []
    bi_tot = Counter()
    for key, c in bi.items():
        bi_tot[key >> _BITS] += c
    tri_tot = Counter()
    for key, c in tri.items():
        tri_tot[key >> _BITS] += c
    for s in sents:
        seq = [BOS] + [wid.get(t, UNK) for t in s] + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            b = seq[i - 1]
            p1.append(uni.get(w, 0) / n_uni)
            # h2 is the existence of the *context* b (a key in the association table),
            # not of the bigram (b, w): a seen context whose successor w is new must
            # still pay the (1 - L2) weight, which is what the model does.
            seen2 = b in bi_tot
            k2 = (b << _BITS) | w
            p2.append(bi[k2] / bi_tot[b] if (seen2 and k2 in bi) else 0.0)
            h2.append(1.0 if seen2 else 0.0)
            if i >= 2:
                a = seq[i - 2]
                ctx3 = (a << _BITS) | b
                seen3 = ctx3 in tri_tot
                k3 = (a << (2 * _BITS)) | (b << _BITS) | w
                p3.append(tri[k3] / tri_tot[ctx3] if (seen3 and k3 in tri) else 0.0)
                h3.append(1.0 if seen3 else 0.0)
            else:
                p3.append(0.0)
                h3.append(0.0)
    return tuple(np.asarray(v, dtype=np.float64) for v in (p3, h3, p2, h2, p1))


def fit_weights(sents, wid, uni, bi, tri, n_uni, grid=19):
    """Grid search (L3, L2) on dev cross-entropy; deterministic."""
    p3, h3, p2, h2, p1 = _dev_probs(sents, wid, uni, bi, tri, n_uni)
    best = (float("inf"), 0.5, 0.5)
    for l3 in np.linspace(0.05, 0.95, grid):
        lower = []
        for l2 in np.linspace(0.05, 0.95, grid):
            pb = h2 * (l2 * p2) + (1.0 - h2 * l2) * p1
            # visible tokens get (1-l2) on p1; unseen bigrams put all mass on p1
            pt = h3 * (l3 * p3) + (1.0 - h3 * l3) * pb
            nll = -np.log(np.maximum(pt, 1e-12)).mean()
            lower.append((nll, l2))
        nll, l2 = min(lower)
        if nll < best[0]:
            best = (nll, float(l3), float(l2))
    return best[1], best[2]


def build(corpus, out, vocab_size=20000, dev=None, dev_frac=0.0, weights=None, seed=0):
    """Build one file from a corpus.  Returns a summary dict.

    dev_frac selects a random fold of that size (seed) to fit the two mixture
    weights; the file's tables are built from the remaining sentences.
    """
    sents = read_sentences(corpus)
    if dev_frac and dev is None:
        idx = list(range(len(sents)))
        random.Random(seed).shuffle(idx)
        k = max(1, int(len(sents) * dev_frac))
        dev_set = set(idx[:k])
        dev_sents = [sents[i] for i in range(len(sents)) if i in dev_set]
        sents = [sents[i] for i in range(len(sents)) if i not in dev_set]
    elif dev is not None:
        dev_sents = read_sentences(dev)
    else:
        dev_sents = []
    words, wid = _vocab_of(sents, vocab_size)
    uni, bi, tri = _count(sents, wid)
    n_uni = sum(uni.values())
    if weights is None:
        if dev_sents:
            weights = fit_weights(dev_sents, wid, uni, bi, tri, n_uni)
        else:
            weights = (0.5, 0.5)
    l3, l2 = float(weights[0]), float(weights[1])

    alloc = Alloc(PAGE)
    tb = _TreeBuilder(alloc)

    # dictionary: word -> wid ; inverse: wid -> word
    d_items = sorted(((w.encode("utf-8"), struct.pack(">I", i)) for i, w in enumerate(words)),
                     key=lambda kv: kv[0])
    i_items = sorted(((struct.pack(">I", i), w.encode("utf-8")) for i, w in enumerate(words)),
                     key=lambda kv: kv[0])
    dict_root = tb.build(d_items)
    i2w_root = tb.build(i_items)

    # unigram counts: dense array of uint32, one value per vocabulary id
    uni_vals = np.zeros(len(words), dtype=">u4")
    for w, c in uni.items():
        uni_vals[w] = c
    raw = uni_vals.tobytes()
    uni_page = alloc.new()
    n_uni_pages = max(1, (len(raw) + PAGE - 1) // PAGE)
    for k in range(1, n_uni_pages):
        alloc.new()
    for k in range(n_uni_pages):
        alloc.write(uni_page + k, raw[k * PAGE:(k + 1) * PAGE])

    # association table: bigrams then trigrams, each a B+tree value of (wid, count)
    ctx_items = []
    grouped = {}
    for key, c in sorted(bi.items()):
        b = key >> _BITS
        w = key & _MASK
        grouped.setdefault(b, []).append((w, c))
    for b in sorted(grouped):
        ctx_items.append((_k_bi(b), _pack_counts(sorted(grouped[b]))))
    grouped = {}
    for key, c in sorted(tri.items()):
        a = key >> (2 * _BITS)
        b = (key >> _BITS) & _MASK
        w = key & _MASK
        grouped.setdefault((a, b), []).append((w, c))
    for a, b in sorted(grouped):
        ctx_items.append((_k_tri(a, b), _pack_counts(sorted(grouped[(a, b)]))))
    ctx_items.sort(key=lambda kv: kv[0])
    ctx_root = tb.build(ctx_items)

    header = {
        "format": 1,
        "page": PAGE,
        "vocab": len(words),
        "dict_root": dict_root,
        "ctx_root": ctx_root,
        "i2w_root": i2w_root,
        "uni_page": uni_page,
        "n_uni_pages": n_uni_pages,
        "weights": [l3, l2],
        "tokens": int(n_uni),
        "sentences": len(sents),
        "uni": int(n_uni),
        "n_pages": len(alloc.pages),
        "n_ctx_keys": len(ctx_items),
    }
    alloc.to_file(out, header)
    return {
        "path": out, "vocab": len(words), "tokens": int(n_uni), "sentences": len(sents),
        "ctx_keys": len(ctx_items), "pages": len(alloc.pages), "weights": [l3, l2],
        "bytes": len(alloc.pages) * PAGE,
    }


class FileModel:
    """Read side of one loopread file.  Reset the pager to count reads per call."""

    def __init__(self, path, cache=0):
        self.path = path
        self.pager = Pager(path, cache=cache)
        self.hdr = read_header(self.pager)
        self.vocab = int(self.hdr["vocab"])
        self.l3, self.l2 = (float(x) for x in self.hdr.get("weights", [0.5, 0.5]))
        self.tokens = int(self.hdr.get("tokens", 0))

    # -- counting -------------------------------------------------------
    def reset(self):
        self.pager.reset()

    @property
    def reads(self):
        return self.pager.reads

    def delta(self, fn, *a, **k):
        r0 = self.pager.reads
        out = fn(*a, **k)
        return out, self.pager.reads - r0

    # -- dictionary -----------------------------------------------------
    def word_id(self, word):
        v = tree_get(self.pager, self.hdr["dict_root"], word.encode("utf-8"))
        return None if v is None else struct.unpack(">I", v)[0]

    def word(self, wid):
        v = tree_get(self.pager, self.hdr["i2w_root"], struct.pack(">I", int(wid)))
        return None if v is None else v.decode("utf-8")

    # -- association table ---------------------------------------------
    def succ(self, a, b=None):
        key = _k_bi(a) if b is None else _k_tri(a, b)
        v = tree_get(self.pager, self.hdr["ctx_root"], key)
        return None if v is None else _unpack_counts(v)

    def p1(self, w):
        """Unigram probability of one word: one page read."""
        i = int(w) * 4
        pg = self.pager.read(self.hdr["uni_page"] + i // PAGE)
        c = struct.unpack_from(">I", pg, i % PAGE)[0]
        return c / self.tokens if self.tokens else 0.0

    def p1_all(self):
        """The whole unigram distribution: n_uni_pages page reads."""
        pages = self.pager.page
        buf = bytearray()
        for k in range(int(self.hdr["n_uni_pages"])):
            buf += self.pager.read(self.hdr["uni_page"] + k)
        arr = np.frombuffer(bytes(buf[: 4 * self.vocab]), dtype=">u4").astype(np.float64)
        return arr / max(1, self.tokens)

    # -- read-out -------------------------------------------------------
    def prob(self, w, ctx):
        """p(w | ctx) for one word id; ctx is up to two words (a, b)."""
        base = self.p1(w)
        if ctx:
            b = int(ctx[-1])
            pairs = self.succ(b)
            if pairs is not None:
                tot = sum(c for _, c in pairs)
                cnt = 0
                for u, c in pairs:
                    if u == w:
                        cnt = c
                        break
                pb = self.l2 * (cnt / tot) + (1.0 - self.l2) * base
            else:
                pb = base
            if len(ctx) >= 2:
                a = int(ctx[-2])
                pairs = self.succ(a, b)
                if pairs is not None:
                    tot = sum(c for _, c in pairs)
                    cnt = 0
                    for u, c in pairs:
                        if u == w:
                            cnt = c
                            break
                    return self.l3 * (cnt / tot) + (1.0 - self.l3) * pb
            return pb
        return base

    def next_dist(self, ctx):
        """The mixed next-word distribution as a numpy vector of length vocab."""
        p = self.p1_all()
        if ctx:
            b = int(ctx[-1])
            pairs = self.succ(b)
            if pairs is not None:
                tot = sum(c for _, c in pairs)
                low = (1.0 - self.l2) * p
                for u, c in pairs:
                    low[u] += self.l2 * c / tot
                p = low
            if len(ctx) >= 2:
                a = int(ctx[-2])
                pairs = self.succ(a, b)
                if pairs is not None:
                    tot = sum(c for _, c in pairs)
                    hi = (1.0 - self.l3) * p
                    for u, c in pairs:
                        hi[u] += self.l3 * c / tot
                    p = hi
        return p

    def top_k(self, ctx, k=1):
        p = self.next_dist(ctx)
        idx = np.argsort(-p, kind="stable")
        out = []
        for i in idx:
            if p[i] <= 0:
                break
            out.append((int(i), float(p[i])))
            if len(out) >= k:
                break
        return out

    # -- scoring and generation -----------------------------------------
    def score_sentences(self, sents):
        """Total nats and tokens; counts reads once from the state the model is in."""
        nats = 0.0
        ntok = 0
        for s in sents:
            ids = []
            for t in s:
                w = self.word_id(t)
                ids.append(UNK if w is None else w)
            seq = [BOS] + ids + [EOS]
            for i in range(1, len(seq)):
                ctx = seq[max(0, i - 2):i]
                nats -= math.log(max(self.prob(seq[i], ctx), 1e-12))
                ntok += 1
        return nats, ntok

    def generate(self, prompt=None, n=40, seed=0, temperature=1.0, top_k=None):
        rng = np.random.default_rng(seed)
        ids = [BOS]
        if prompt:
            for t in prompt:
                w = self.word_id(t)
                ids.append(UNK if w is None else w)
        out = []
        for _ in range(n):
            p = self.next_dist(ids[-2:])
            if temperature != 1.0:
                p = p ** (1.0 / temperature)
            if top_k is not None and top_k < len(p):
                cut = np.sort(p)[-top_k]
                p = np.where(p >= cut, p, 0.0)
            s = p.sum()
            if s <= 0:
                break
            p = p / s
            w = int(rng.choice(len(p), p=p))
            out.append(w)
            ids.append(w)
        return out
