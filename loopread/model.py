"""A file-bound language model: dictionary, association table, a B-tree in one file.

Build: one pass over a corpus counts unigrams, bigrams and trigrams; the dictionary
(word -> id), the inverse table (id -> word) and the association table (context ->
successor counts) go into one file as three bulk-loaded B+trees; the unigram counts
are a dense page array and, for the discounted read-out, the continuation counts
(N1+(. w): the number of distinct predecessors of w) are a second dense array.

Two read-outs share the same tables.  The first build used the interpolated mixture

    p(w | a, b) = L3 * p3(w | a, b) + (1 - L3) * [L2 * p2(w | b) + (1 - L2) * p1(w)]

where p3 and p2 are the normalised successor counts and p1 the unigram frequency.  The
default, and the one this study reports, is interpolated absolute discounting
(Kneser-Ney):

    p1(w)       = N1+(. w) / N1+(. .)
    p2(w | b)   = max(c(b, w) - D2, 0) / c(b) + D2 * N1+(b, .) / c(b) * p1(w)
    p3(w | a,b) = max(c(a, b, w) - D3, 0) / c(a, b)
                  + D3 * N1+(a, b, .) / c(a, b) * p2(w | b)

where N1+(ctx, .) is the number of distinct successors of a context (the length of its
stored list) and c(ctx) the sum of its counts: both are in the stored value, so a
discounted read costs no more pages than a mixture read.  If a context has no key the
lower order carries the mass.  The discounts D3, D2 are fitted on a held-out fold, or
estimated from the count histogram (Ney) when no fold is given.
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


def _stats(pairs, w):
    """(total count of the context, number of distinct successors, count of w)."""
    tot = 0
    cnt = 0
    for u, c in pairs:
        tot += c
        if u == w:
            cnt = c
    return tot, len(pairs), cnt


def _vocab_of(sents, vocab_size):
    counts = Counter()
    for s in sents:
        counts.update(s)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked = [kv for kv in ranked if kv[0] not in SPECIALS]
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


def _continuation(bi):
    """N1+(. w): how many distinct words precede w in the bigram table."""
    cont = Counter()
    for key in bi:
        cont[key & _MASK] += 1
    return cont


def _group(bi, tri):
    bi_by = {}
    for key, c in sorted(bi.items()):
        bi_by.setdefault(key >> _BITS, []).append((key & _MASK, c))
    tri_by = {}
    for key, c in sorted(tri.items()):
        a = key >> (2 * _BITS)
        b = (key >> _BITS) & _MASK
        tri_by.setdefault((a, b), []).append((key & _MASK, c))
    return bi_by, tri_by


def _discount_from_counts(counts):
    """Ney's estimate D = n1 / (n1 + 2 n2) over one order's counts.

    The estimate needs both a count of 1 and a count of 2 to exist; on a corpus whose
    facts are each stated once (the world) or on a toy corpus it is degenerate, so it
    falls back to 3/4.  The LM arm fits the discounts on a held-out fold instead.
    """
    n1 = n2 = 0
    for c in counts:
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
    if n1 <= 0 or n2 <= 0:
        return 1.0
    return float(n1) / (n1 + 2.0 * n2)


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
        for l2 in np.linspace(0.05, 0.95, grid):
            pb = h2 * (l2 * p2) + (1.0 - h2 * l2) * p1
            pt = h3 * (l3 * p3) + (1.0 - h3 * l3) * pb
            nll = -np.log(np.maximum(pt, 1e-12)).mean()
            if nll < best[0]:
                best = (nll, float(l3), float(l2))
    return best[1], best[2]


def _dev_stats(sents, wid, cont, cont_total, bi_by, tri_by):
    """Per-token counts needed to evaluate the discounted read-out on a dev fold."""
    keys = ("p1", "seen2", "cnt2", "tot2", "n2", "seen3", "cnt3", "tot3", "n3")
    rows = {k: [] for k in keys}
    tot2 = {b: sum(c for _, c in v) for b, v in bi_by.items()}
    tot3 = {k: sum(c for _, c in v) for k, v in tri_by.items()}
    look2 = {b: dict(v) for b, v in bi_by.items()}
    look3 = {k: dict(v) for k, v in tri_by.items()}
    for s in sents:
        seq = [BOS] + [wid.get(t, UNK) for t in s] + [EOS]
        for i in range(1, len(seq)):
            w = seq[i]
            b = seq[i - 1]
            rows["p1"].append(cont.get(w, 0) / max(1, cont_total))
            if b in tot2:
                rows["seen2"].append(1.0)
                rows["cnt2"].append(look2[b].get(w, 0))
                rows["tot2"].append(tot2[b])
                rows["n2"].append(len(bi_by[b]))
            else:
                rows["seen2"].append(0.0)
                rows["cnt2"].append(0.0)
                rows["tot2"].append(1.0)
                rows["n2"].append(0.0)
            if i >= 2 and (seq[i - 2], b) in tot3:
                k = (seq[i - 2], b)
                rows["seen3"].append(1.0)
                rows["cnt3"].append(look3[k].get(w, 0))
                rows["tot3"].append(tot3[k])
                rows["n3"].append(len(tri_by[k]))
            else:
                rows["seen3"].append(0.0)
                rows["cnt3"].append(0.0)
                rows["tot3"].append(1.0)
                rows["n3"].append(0.0)
    return {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}


def fit_discounts(st, grid=11, lo=0.05, hi=0.95):
    """Grid search (D3, D2) on dev cross-entropy; deterministic."""
    p1 = st["p1"]
    best = (float("inf"), 0.75, 0.75)
    for d3 in np.linspace(lo, hi, grid):
        for d2 in np.linspace(lo, hi, grid):
            pb = (st["seen2"] * (np.maximum(st["cnt2"] - d2, 0.0) / st["tot2"]
                                  + d2 * st["n2"] / st["tot2"] * p1)
                  + (1.0 - st["seen2"]) * p1)
            pt = (st["seen3"] * (np.maximum(st["cnt3"] - d3, 0.0) / st["tot3"]
                                  + d3 * st["n3"] / st["tot3"] * pb)
                  + (1.0 - st["seen3"]) * pb)
            nll = -np.log(np.maximum(pt, 1e-12)).mean()
            if nll < best[0]:
                best = (nll, float(d3), float(d2))
    return best[1], best[2]


def build(corpus, out, vocab_size=20000, dev=None, dev_frac=0.0, weights=None, seed=0,
          smoothing="disc", discounts=None):
    """Build one file from a corpus.  Returns a summary dict.

    dev_frac selects a random fold of that size (seed) to fit the read-out's two
    parameters (the discounts, or, for smoothing='interp', the mixture weights); the
    file's tables are built from the remaining sentences.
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
    if smoothing not in ("disc", "interp"):
        raise ValueError("unknown smoothing %r" % (smoothing,))
    words, wid = _vocab_of(sents, vocab_size)
    uni, bi, tri = _count(sents, wid)
    n_uni = sum(uni.values())
    cont = _continuation(bi)
    cont_total = len(bi)
    bi_types, tri_types = len(bi), len(tri)
    bi_by, tri_by = _group(bi, tri)

    disc = [0.75, 0.75]
    disc_hist = [_discount_from_counts(tri.values()), _discount_from_counts(bi.values())]
    if smoothing == "disc":
        if discounts is not None:
            disc = [float(discounts[0]), float(discounts[1])]
        elif dev_sents:
            st = _dev_stats(dev_sents, wid, cont, cont_total, bi_by, tri_by)
            disc = list(fit_discounts(st))
        # otherwise the fixed 3/4: the histogram estimate is degenerate when the
        # corpus states every fact once (a table of facts, not of text)
        if weights is None:
            weights = (0.5, 0.5)
    elif weights is None:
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

    def _dense(counter):
        vals = np.zeros(len(words), dtype=">u4")
        for w, c in counter.items():
            vals[w] = c
        raw = vals.tobytes()
        first = alloc.new()
        n_pages = max(1, (len(raw) + PAGE - 1) // PAGE)
        for k in range(1, n_pages):
            assert alloc.new() == first + k
        for k in range(n_pages):
            alloc.write(first + k, raw[k * PAGE:(k + 1) * PAGE])
        return first, n_pages

    # unigram counts: dense array of uint32, one value per vocabulary id
    uni_page, n_uni_pages = _dense(uni)
    # continuation counts: dense array of uint32, N1+(. w)
    cont_page, n_cont_pages = _dense(cont)

    # association table: bigrams then trigrams, each a B+tree value of (wid, count)
    ctx_items = [(_k_bi(b), _pack_counts(bi_by[b])) for b in sorted(bi_by)]
    ctx_items += [(_k_tri(a, b), _pack_counts(tri_by[(a, b)])) for (a, b) in sorted(tri_by)]
    ctx_items.sort(key=lambda kv: kv[0])
    del bi_by, tri_by, bi, tri   # keep the peak down on a multi-million-token corpus
    ctx_root = tb.build(ctx_items)

    header = {
        "format": 2,
        "page": PAGE,
        "vocab": len(words),
        "dict_root": dict_root,
        "ctx_root": ctx_root,
        "i2w_root": i2w_root,
        "uni_page": uni_page,
        "n_uni_pages": n_uni_pages,
        "cont_page": cont_page,
        "n_cont_pages": n_cont_pages,
        "cont_total": int(cont_total),
        "weights": [l3, l2],
        "smoothing": smoothing,
        "disc": disc,
        "disc_hist": disc_hist,
        "tokens": int(n_uni),
        "sentences": len(sents),
        "uni": int(n_uni),
        "n_pages": len(alloc.pages),
        "n_ctx_keys": len(ctx_items),
        "n_bi_types": int(bi_types),
        "n_tri_types": int(tri_types),
    }
    alloc.to_file(out, header)
    return {
        "path": out, "vocab": len(words), "tokens": int(n_uni), "sentences": len(sents),
        "ctx_keys": len(ctx_items), "pages": len(alloc.pages), "weights": [l3, l2],
        "smoothing": smoothing, "disc": disc, "disc_hist": disc_hist,
        "bytes": len(alloc.pages) * PAGE,
        "bi_types": int(bi_types), "tri_types": int(tri_types),
    }


class FileModel:
    """Read side of one loopread file.  Reset the pager to count reads per call."""

    def __init__(self, path, cache=0):
        self.path = path
        self.pager = Pager(path, cache=cache)
        self.hdr = read_header(self.pager)
        self.vocab = int(self.hdr["vocab"])
        self.l3, self.l2 = (float(x) for x in self.hdr.get("weights", [0.5, 0.5]))
        self.smoothing = self.hdr.get("smoothing", "interp")
        self.d3, self.d2 = (float(x) for x in self.hdr.get("disc", [0.75, 0.75]))
        self.cont_total = int(self.hdr.get("cont_total", 0))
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
        buf = bytearray()
        for k in range(int(self.hdr["n_uni_pages"])):
            buf += self.pager.read(self.hdr["uni_page"] + k)
        arr = np.frombuffer(bytes(buf[: 4 * self.vocab]), dtype=">u4").astype(np.float64)
        return arr / max(1, self.tokens)

    def p1c(self, w):
        """Continuation unigram N1+(. w) / N1+(. .): one page read."""
        i = int(w) * 4
        pg = self.pager.read(self.hdr["cont_page"] + i // PAGE)
        c = struct.unpack_from(">I", pg, i % PAGE)[0]
        return c / self.cont_total if self.cont_total else 0.0

    def p1c_all(self):
        buf = bytearray()
        for k in range(int(self.hdr.get("n_cont_pages", 0))):
            buf += self.pager.read(self.hdr["cont_page"] + k)
        arr = np.frombuffer(bytes(buf[: 4 * self.vocab]), dtype=">u4").astype(np.float64)
        return arr / max(1, self.cont_total)

    # -- read-out -------------------------------------------------------
    def prob(self, w, ctx):
        """p(w | ctx) for one word id; ctx is up to two words (a, b)."""
        if self.smoothing == "disc":
            base = self.p1c(w)
            if not ctx:
                return base
            b = int(ctx[-1])
            pairs = self.succ(b)
            if pairs is not None:
                tot, n, cnt = _stats(pairs, w)
                pb = max(cnt - self.d2, 0.0) / tot + (self.d2 * n / tot) * base
            else:
                pb = base
            if len(ctx) >= 2:
                pairs = self.succ(int(ctx[-2]), b)
                if pairs is not None:
                    tot, n, cnt = _stats(pairs, w)
                    return max(cnt - self.d3, 0.0) / tot + (self.d3 * n / tot) * pb
            return pb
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
        """The read-out as a numpy vector of length vocab."""
        if self.smoothing == "disc":
            p = self.p1c_all()
            if ctx:
                b = int(ctx[-1])
                pairs = self.succ(b)
                if pairs is not None:
                    tot = sum(c for _, c in pairs)
                    n = len(pairs)
                    low = (self.d2 * n / tot) * p
                    for u, c in pairs:
                        low[u] += max(c - self.d2, 0.0) / tot
                    p = low
                if len(ctx) >= 2:
                    pairs = self.succ(int(ctx[-2]), b)
                    if pairs is not None:
                        tot = sum(c for _, c in pairs)
                        n = len(pairs)
                        hi = (self.d3 * n / tot) * p
                        for u, c in pairs:
                            hi[u] += max(c - self.d3, 0.0) / tot
                        p = hi
            return p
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
        """Total nats and tokens; reads are counted by the pager."""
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

    def explain_sentences(self, sents):
        """Score like score_sentences and attribute each token to the read-out order it
        had to use.  Diagnostic only: it re-reads the contexts, so its page count is not
        the model's.

        Categories: unk (the token is the unknown word); trigram_hit (the trigram key
        holds it); trigram_backoff (the trigram key exists but does not hold it);
        bigram_hit; bigram_backoff; unigram (no key at either order).
        """
        out = {}
        for s in sents:
            ids = []
            for t in s:
                w = self.word_id(t)
                ids.append(UNK if w is None else w)
            seq = [BOS] + ids + [EOS]
            for i in range(1, len(seq)):
                w = seq[i]
                a = seq[i - 2] if i >= 2 else None
                b = seq[i - 1]
                if w == UNK:
                    cat = "unk"
                else:
                    p3 = self.succ(a, b) if a is not None else None
                    if p3 is not None and any(u == w for u, _ in p3):
                        cat = "trigram_hit"
                    elif p3 is not None:
                        cat = "trigram_backoff"
                    else:
                        p2 = self.succ(b)
                        if p2 is not None and any(u == w for u, _ in p2):
                            cat = "bigram_hit"
                        elif p2 is not None:
                            cat = "bigram_backoff"
                        else:
                            cat = "unigram"
                nats = -math.log(max(self.prob(w, seq[max(0, i - 2):i]), 1e-12))
                n, tot = out.get(cat, (0, 0.0))
                out[cat] = (n + 1, tot + nats)
        return out

    def generate(self, prompt=None, n=40, seed=0, temperature=1.0, top_k=None, bounce=True):
        """Sample n words.  With bounce, a sentence end starts a new sentence at BOS
        (the read-out loops forever after <eos> otherwise)."""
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
            if bounce and w == EOS:
                ids = [BOS]
        return out
