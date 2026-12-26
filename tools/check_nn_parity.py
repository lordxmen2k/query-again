"""Check that the numpy read-out (loopread.nn) and the torch model agree.

Run with the torch interpreter (the venv):
    /workspace/.venv/bin/python tools/check_nn_parity.py
It builds a random TinyGPT, exports it as .nn, then compares the logits and a
sentence's nats per token between torch (float32) and NeuralModel (float16 file).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from train_nn import TinyGPT, export
from loopread.nn import BOS, NeuralModel


def main():
    V, D, L, H, C = 61, 32, 2, 4, 12
    torch.manual_seed(3)
    m = TinyGPT(V, D, L, H, C)
    m.eval()
    words = ["<unk>", "<bos>", "<eos>"] + ["w%d" % i for i in range(V - 3)]
    cfg = {"d_model": D, "n_layer": L, "n_head": H, "ctx": C, "vocab": V}
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "t.nn")
    export(m, cfg, words, path, D)
    nm = NeuralModel(path, cache=0)
    seq = [BOS, 5, 7, 11, 13, 2]
    with torch.no_grad():
        lg_t = m(torch.tensor([seq])).numpy().astype(np.float64)
    lg_n = nm.logits(seq).astype(np.float64)
    err = float(np.max(np.abs(lg_t - lg_n)))
    print("max |logit_torch - logit_numpy| = %.4f" % err)
    lt = lg_t[0, -1]; lnv = lg_n[-1]
    p_t = np.exp(lt - lt.max()); p_t /= p_t.sum()
    p_n = np.exp(lnv - lnv.max()); p_n /= p_n.sum()
    print("max |p_torch - p_numpy| = %.5f" % float(np.max(np.abs(p_t - p_n))))
    print("numpy reads for one logits call: %d; model pages: %d"
          % (nm.reads - nm.load_reads, nm.n_pages))
    s = [3, 4, 5, 6, 2]
    with torch.no_grad():
        x = torch.tensor([[BOS] + s])
        lg = m(x)[0]
        l = lg - lg.max(-1, keepdim=True).values
        lse = torch.log(torch.exp(l).sum(-1))[1:]
        nats_t = float((lse - l[torch.arange(1, len(s) + 1), torch.tensor(s)]).sum())
    nm.reset()
    nats_n, ntok = nm.score_sentences([[words[i] for i in s[:-1]]])
    print("torch nats %.4f over %d; numpy nats %.4f over %d"
          % (nats_t, len(s), nats_n, ntok))
    assert err < 0.2, "numpy and torch logits disagree"
    # record the numbers so the manuscript gate can quote them
    evaldir = os.path.join(os.path.dirname(HERE), "eval")
    os.makedirs(evaldir, exist_ok=True)
    with open(os.path.join(evaldir, "nn_parity.json"), "w") as f:
        json.dump({"max_logit_diff": err,
                   "max_prob_diff": float(np.max(np.abs(p_t - p_n))),
                   "nats_torch": nats_t, "nats_numpy": nats_n,
                   "nats_tokens_torch": len(s), "nats_tokens_numpy": ntok,
                   "reads_one_call": int(nm.reads - nm.load_reads),
                   "pages": int(nm.n_pages), "config": cfg}, f, indent=1)
    print("PARITY OK")


if __name__ == "__main__":
    main()
