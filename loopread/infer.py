"""Inference: query a built loopread file.

One class, five questions the model can be asked, each answered from the file alone
and each reporting the page reads it cost:

    inf = Inference("data/world_obs100.loop")
    inf.info()                              # what is in the file
    inf.next_words("the grand")             # the read-out: top words and probabilities
    inf.ask("dojir", ["sarek", "sarek"])   # the loop: start word + relation words -> answer
    inf.complete("the war", n=20)           # sample from the read-out
    inf.score("the cat sat")                # nats and perplexity of a sentence
    inf.explain("the cat sat")              # which order the read-out had to fall back on

Reads are counted by the pager for every call and reset at the start of it; hits counts
the pages served from the pager cache (cache=256 by default, so a fresh engine reads
cold and a long-lived one gets warm; pass cache=0 to count every page access).  A word
the dictionary does not hold is not guessed: next_words and complete map it to the
unknown token as the builder does, and ask abstains (answer None) -- rule 4 of the
design.

next_words, ask and score are deterministic; complete takes a seed.
"""
from __future__ import annotations

import math
import os

from .model import BOS, EOS, UNK, FileModel
from .readout import _top, one_hop, one_hop_adaptive
from .text import tokenise


class Inference:
    """The inference side of one loopread file: load once, query many times."""

    def __init__(self, path, cache=256):
        self.path = path
        self.model = FileModel(path, cache=cache)
        self.model.pager.reset()

    # -- counting -------------------------------------------------------
    @property
    def pager(self):
        return self.model.pager

    @property
    def reads(self):
        return self.model.reads

    def reset(self):
        self.model.pager.reset()

    # -- helpers --------------------------------------------------------
    def _words(self, text_or_words):
        return tokenise(text_or_words) if isinstance(text_or_words, str) else list(text_or_words)

    def _ids(self, words):
        ids, unknown = [], []
        for w in words:
            i = self.model.word_id(w)
            if i is None:
                unknown.append(w)
                ids.append(UNK)
            else:
                ids.append(i)
        return ids, unknown

    def _show(self, state, top):
        bits = sorted(state.items(), key=lambda kv: -kv[1])[:top]
        return [[self.model.word(w), float(p)] for w, p in bits]

    def _c(self):
        """The reads and cache hits of the call so far."""
        return {"reads": int(self.model.reads), "hits": int(self.model.pager.hits)}

    # -- the five questions ---------------------------------------------
    def info(self):
        h = self.model.hdr
        keys = ("format", "vocab", "tokens", "sentences", "n_ctx_keys", "n_bi_types",
                "n_tri_types", "n_pages", "smoothing", "disc", "disc_hist", "weights")
        out = {k: h.get(k) for k in keys}
        out["bytes"] = os.path.getsize(self.path)
        out["path"] = os.path.abspath(self.path)
        return out

    def next_words(self, context, k=5):
        """The read-out for a context of up to two words: top k words, the special mass
        and the reads it cost.  A context word missing from the dictionary is reported
        in unknown and read as the unknown token."""
        self.reset()
        words = self._words(context)
        used = words[-2:]
        ids, unknown = self._ids(used)
        p = self.model.next_dist(ids)
        top = [[self.model.word(w), float(q)] for w, q in _top(p, k)]
        return {"context": used, "unknown": unknown, "top": top,
                "special": {"<unk>": float(p[UNK]), "<eos>": float(p[EOS]),
                            "<bos>": float(p[BOS])},
                **self._c()}

    def ask(self, start, rels, beam=2, rho=0.0, stop=False, top=5):
        """The loop: start word, relation words.  Returns the state after the hops, the
        hop by hop trace, confidence, support and reads.  An unknown start or relation
        word abstains: answer None, abstained True."""
        self.reset()
        s = self.model.word_id(start)
        rel_ids, missing = [], []
        for r in rels:
            i = self.model.word_id(r)
            if i is None:
                missing.append(r)
            rel_ids.append(i)
        if s is None or missing:
            why = ("start word not in the dictionary: %s" % start) if s is None else \
                  ("relation word not in the dictionary: %s" % ", ".join(missing))
            return {"start": start, "rels": list(rels), "answer": None, "abstained": True,
                    "reason": why, "hops": 0, "support": 0, "confidence": 0.0,
                    **self._c(), "trace": []}
        state = {int(s): 1.0}
        trace = []
        hops = 0
        rel_set = set(rel_ids)
        for t, (r, rid) in enumerate(zip(rels, rel_ids), 1):
            if rho > 0.0:
                state = one_hop_adaptive(self.model, state, int(rid), rho=rho, wide=beam)
            else:
                state = one_hop(self.model, state, int(rid), beam=beam)
            hops = t
            trace.append({"hop": t, "rel": r, "top": self._show(state, top),
                          "reads": self.reads})
            if not state:
                break
            if stop and t < len(rels):
                if max(state.items(), key=lambda kv: kv[1])[0] in rel_set:
                    break
        answer = self._show(state, top)
        return {"start": start, "rels": list(rels), "answer": answer, "abstained": False,
                "hops": hops, "support": len(state),
                "confidence": float(max(state.values())) if state else 0.0,
                **self._c(), "trace": trace}

    def complete(self, prompt="", n=20, seed=0, temperature=0.8, top_k=None, bounce=True):
        """Sample n words after the prompt from the read-out."""
        self.reset()
        words = self._words(prompt)
        ids = self.model.generate(words or None, n=n, seed=seed,
                                  temperature=temperature, top_k=top_k, bounce=bounce)
        tokens = list(words) + [self.model.word(w) or "<unk>" for w in ids]
        return {"prompt": words, "tokens": tokens, "text": " ".join(tokens),
                "n": len(ids), "seed": seed, **self._c()}

    def score(self, sentence):
        """Nats and perplexity of one sentence, scored as the builder sees it: BOS, the
        words, EOS, so n words are n+1 predicted tokens."""
        self.reset()
        words = self._words(sentence)
        nats, ntok = self.model.score_sentences([words])
        return {"words": len(words), "tokens": ntok, "nats": nats,
                "nats_per_token": nats / ntok if ntok else 0.0,
                "ppl": math.exp(nats / ntok) if ntok else 1.0, **self._c()}

    def explain(self, sentence):
        """Score one sentence and attribute every token to the read-out order it had to
        use: unk, trigram_hit, trigram_backoff, bigram_hit, bigram_backoff, unigram."""
        self.reset()
        words = self._words(sentence)
        out = self.model.explain_sentences([words])
        tot = sum(c for c, _ in out.values())
        nats = sum(n for _, n in out.values())
        return {"tokens": tot, "nats_per_token": nats / tot if tot else 0.0,
                "ppl": math.exp(nats / tot) if tot else 1.0,
                "by_order": {k: {"n": c, "share": c / tot if tot else 0.0,
                                 "nats_per_token": n / c if c else 0.0,
                                 "nats": n}
                             for k, (c, n) in sorted(out.items(), key=lambda kv: -kv[1][1])},
                **self._c()}
