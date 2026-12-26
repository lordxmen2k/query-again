"""A learned read-out: a small transformer whose weights live in a paged file.

The count read-out of loopread.model answers from a table of contexts; this one
answers from a fixed set of learned parameters.  Both sit behind the same interface
(next_dist, word_id, word, score_sentences, reads), so the whole instrument of the
paper -- the loop, the odds gate, the recall, the page accounting -- runs on either
without a change.  What changes is the storage behaviour: a table is sparse to read
(a path through a B+tree) and large on disk; a parametric model is dense (every token
reads the parameter pages) and small on disk.

File format (page 4096 bytes):

    page 0        b"LOOPNN01" | u32 json_len | header JSON
    next pages    vocabulary JSON (a list of words, utf-8)
    then          each tensor: float16, row-major, page aligned

The header names every tensor with its page, byte length and shape.  A forward pass
reads the tensors it needs through Pager.read, so every page the model touches is
counted and the page cache decides what is resident.

Architecture (mirrored by tools/train_nn.py): a decoder-only transformer, no biases
anywhere, tied input/output embedding, exact GELU, causal attention, LayerNorm eps
1e-5.  Weights are kept in float16 in the file and computed in float32.
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np
from scipy.special import erf

from .store import PAGE, Pager

MAGIC = b"LOOPNN01"
BOS, EOS, UNK = 1, 2, 0
SQRT2 = math.sqrt(2.0)


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / SQRT2))


def _softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


# --------------------------------------------------------------------- build
def build_nn_file(tensors, vocab, config, out_path, page=PAGE):
    """Write the parameters of one model into a paged file.

    tensors: mapping name -> numpy array (any float dtype); stored as float16 in the
    order given.  vocab: list of words, id = position.  config: small JSON dictionary
    (must hold d_model, n_layer, n_head, ctx, vocab).
    """
    hdr = {"format": "LOOPNN01",
           "config": dict(config),
           "vocab": int(len(vocab)),
           "tensors": []}
    vb = json.dumps(list(vocab), ensure_ascii=False).encode("utf-8")
    vb_pages = max(1, (len(vb) + page - 1) // page)
    cur = 1 + vb_pages
    blobs = []
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f2")
        raw = a.tobytes()
        n = max(1, (len(raw) + page - 1) // page)
        hdr["tensors"].append({"name": name, "page": cur, "nbytes": len(raw),
                               "shape": list(a.shape)})
        blobs.append((cur, n, raw))
        cur += n
    hb = json.dumps(hdr, ensure_ascii=False).encode("utf-8")
    if len(hb) + 12 > page:
        raise ValueError("header does not fit one page (%d bytes)" % len(hb))
    with open(out_path, "wb") as f:
        head = MAGIC + struct.pack("<I", len(hb)) + hb
        f.write(head + b"\x00" * (page - len(head)))
        f.write(vb + b"\x00" * (vb_pages * page - len(vb)))
        for p0, n, raw in blobs:
            f.write(raw + b"\x00" * (n * page - len(raw)))
    return {"pages": cur, "bytes": cur * page, "vocab": len(vocab),
            "tensors": {t["name"]: t["shape"] for t in hdr["tensors"]}}


# --------------------------------------------------------------------- model
class NeuralModel:
    """Read side of one .nn file: the same read-out interface as FileModel.

    cache is the number of pages the pager keeps (0 = every page access is a read).
    """

    def __init__(self, path, cache=0):
        self.path = path
        self.pager = Pager(path, cache=cache)
        self.page = self.pager.page
        p0 = self.pager.read(0)
        if p0[:8] != MAGIC:
            raise ValueError("%s is not a .nn file" % path)
        n = struct.unpack_from("<I", p0, 8)[0]
        self.hdr = json.loads(p0[12:12 + n].decode("utf-8"))
        self.config = self.hdr["config"]
        self.d = int(self.config["d_model"])
        self.L = int(self.config["n_layer"])
        self.H = int(self.config["n_head"])
        self.ctx = int(self.config["ctx"])
        self.spec = {t["name"]: t for t in self.hdr["tensors"]}
        # vocabulary: read once, kept in memory; words and ids are small
        vb = bytearray()
        cur = 1
        while True:
            blob = self.pager.read(cur)
            vb += blob
            cur += 1
            try:
                words = json.loads(vb.rstrip(b"\x00").decode("utf-8"))
                break
            except (ValueError, UnicodeDecodeError):
                if cur > 4000:
                    raise
        self.words = words
        self.vocab = len(words)
        self.wid = {w: i for i, w in enumerate(words)}
        self.load_reads = self.pager.reads
        self.calls = 0

    # -- counting -------------------------------------------------------
    @property
    def reads(self):
        return self.pager.reads

    def reset(self):
        self.pager.reset()

    @property
    def n_pages(self):
        return max(t["page"] + (t["nbytes"] + self.page - 1) // self.page
                   for t in self.spec.values())

    # -- dictionary -----------------------------------------------------
    def word_id(self, word):
        return self.wid.get(word)

    def word(self, wid):
        i = int(wid)
        return self.words[i] if 0 <= i < self.vocab else None

    # -- parameters, read through the pager ------------------------------
    def _tensor(self, name):
        t = self.spec[name]
        n = (t["nbytes"] + self.page - 1) // self.page
        buf = bytearray()
        for k in range(n):
            buf += self.pager.read(t["page"] + k)
        a = np.frombuffer(bytes(buf[:t["nbytes"]]), dtype="<f2").astype(np.float32)
        return a.reshape(t["shape"])

    # -- forward ---------------------------------------------------------
    def logits(self, seq):
        """Logits for every position of one sequence (length <= ctx), [T, V]."""
        wte = self._tensor("wte")
        z = self._forward(seq, wte)
        self.calls += 1
        return z @ wte.T

    def hidden(self, seq):
        """The last hidden state (after the final LayerNorm) per position, [T, D].

        This is the representation the kNN index keys on: the same vector the
        output layer reads, before the tied embedding turns it into logits."""
        return self.forward(seq)[0]

    def forward(self, seq):
        """(hidden states [T, D], logits [T, V]) in one pass over the file."""
        wte = self._tensor("wte")
        z = self._forward(seq, wte)
        self.calls += 1
        return z, z @ wte.T

    def _forward(self, seq, wte):
        seq = [int(x) for x in seq]
        T = len(seq)
        if T > self.ctx:
            raise ValueError("sequence of %d exceeds ctx %d" % (T, self.ctx))
        z = wte[seq] + self._tensor("wpe")[:T]
        mask = np.triu(np.ones((T, T), dtype=bool), 1)
        for i in range(self.L):
            g1 = self._tensor("h%d.ln1.g" % i)
            b1 = self._tensor("h%d.ln1.b" % i)
            want = self._tensor("h%d.attn_w" % i)      # [3D, D]
            h = _ln(z, g1, b1)
            qkv = h @ want.T
            q, k, v = np.split(qkv, 3, axis=1)
            dh = self.d // self.H
            q = q.reshape(T, self.H, dh).transpose(1, 0, 2)
            k = k.reshape(T, self.H, dh).transpose(1, 0, 2)
            v = v.reshape(T, self.H, dh).transpose(1, 0, 2)
            att = q @ np.swapaxes(k, -1, -2) / math.sqrt(dh)
            att = np.where(mask[None], -1e30, att)
            att = _softmax(att, axis=-1)
            out = (att @ v).transpose(1, 0, 2).reshape(T, self.d)
            z = z + out @ self._tensor("h%d.proj_w" % i).T
            g2 = self._tensor("h%d.ln2.g" % i)
            b2 = self._tensor("h%d.ln2.b" % i)
            h = _ln(z, g2, b2)
            m = _gelu(h @ self._tensor("h%d.fc_w" % i).T)
            z = z + m @ self._tensor("h%d.mlp_w" % i).T
        z = _ln(z, self._tensor("ln_f.g"), self._tensor("ln_f.b"))
        return z

    def next_dist(self, ctx):
        """p(. | ctx) as a float64 vector of length vocab; ctx is up to two words."""
        seq = [BOS] + [int(c) for c in ctx][-2:]
        lg = self.logits(seq)[-1]
        return _softmax(lg.astype(np.float64)).astype(np.float64)

    def score_sentences(self, sents):
        """(nats, tokens) over a list of token lists, exactly as FileModel scores."""
        nats, ntok = 0.0, 0
        for s in sents:
            ids = []
            for t in s:
                w = self.word_id(t)
                ids.append(UNK if w is None else w)
            seq = [BOS] + ids + [EOS]
            start = 0
            while start < len(seq) - 1:
                chunk = seq[start:start + self.ctx]
                if len(chunk) < 2:
                    break
                lg = self.logits(chunk)
                lg = lg - lg.max(axis=-1, keepdims=True)
                lse = np.log(np.exp(lg).sum(axis=-1))
                for i in range(1, len(chunk)):
                    nats -= float(lg[i, chunk[i]] - lse[i])
                    ntok += 1
                start += len(chunk) - 1
        return nats, ntok
