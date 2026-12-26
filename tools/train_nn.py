"""Train a small transformer read-out and write it as a paged .nn file.

    python3 tools/train_nn.py --data data/wt103_1m.txt --out data/wt103_1m_nn \
        --vocab 4000 --d-model 128 --n-layer 2 --n-head 4 --ctx 64 --batch 64 \
        --epochs 2 --lr 3e-3 --seed 0

The architecture is mirrored exactly by loopread/nn.py (no biases, tied embedding,
exact GELU, causal attention, LayerNorm eps 1e-5); the weights are exported to
float16 and written with loopread.nn.build_nn_file, so that inference needs only
numpy.  Sentences are cut into windows [BOS] + tokens + [EOS] at stride ctx-1, the
same chunking that NeuralModel.score_sentences uses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loopread.nn import BOS, EOS, UNK, build_nn_file
from loopread.model import _vocab_of
from loopread.text import read_sentences


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.mlp = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.attn(h).split(C, dim=2)
        dh = C // self.h
        q = q.view(B, T, self.h, dh).transpose(1, 2)
        k = k.view(B, T, self.h, dh).transpose(1, 2)
        v = v.view(B, T, self.h, dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        att = att.masked_fill(mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(F.gelu(self.fc(self.ln2(x))))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab, d, layers, heads, ctx):
        super().__init__()
        self.ctx = ctx
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        return x @ self.wte.weight.t()


def windows_of(sents, wid, ctx):
    out = []
    for s in sents:
        ids = [wid.get(t, UNK) for t in s]
        seq = [BOS] + ids + [EOS]
        for start in range(0, len(seq) - 1, ctx - 1):
            win = seq[start:start + ctx]
            if len(win) >= 2:
                out.append(win)
    return out


def export(model, cfg, words, out_path, d):
    sd = model.state_dict()
    tensors = {"wte": sd["wte.weight"].detach().numpy(),
               "wpe": sd["wpe.weight"].detach().numpy()}
    for i in range(cfg["n_layer"]):
        p = "blocks.%d." % i
        tensors["h%d.ln1.g" % i] = sd[p + "ln1.weight"].detach().numpy()
        tensors["h%d.ln1.b" % i] = sd[p + "ln1.bias"].detach().numpy()
        tensors["h%d.attn_w" % i] = sd[p + "attn.weight"].detach().numpy()
        tensors["h%d.proj_w" % i] = sd[p + "proj.weight"].detach().numpy()
        tensors["h%d.ln2.g" % i] = sd[p + "ln2.weight"].detach().numpy()
        tensors["h%d.ln2.b" % i] = sd[p + "ln2.bias"].detach().numpy()
        tensors["h%d.fc_w" % i] = sd[p + "fc.weight"].detach().numpy()
        tensors["h%d.mlp_w" % i] = sd[p + "mlp.weight"].detach().numpy()
    tensors["ln_f.g"] = sd["ln_f.weight"].detach().numpy()
    tensors["ln_f.b"] = sd["ln_f.bias"].detach().numpy()
    info = build_nn_file(tensors, words, cfg, out_path)
    # number of parameters, float16 (the stored file) and float32 (an in-memory copy)
    npar = sum(int(np.prod(t.shape)) for t in tensors.values())
    info["params"] = npar
    info["param_bytes_f16"] = npar * 2
    return info


def train_one(data, out, vocab=4000, d_model=128, n_layer=2, n_head=4, ctx=64,
              batch=64, epochs=2, steps=0, lr=3e-3, wd=0.01, seed=0, dev_sents=0,
              threads=2, quiet=False):
    """Train one model and write <out>.nn and <out>.json; returns the meta dict.

    Kept as a function so a sweep (tools/train_worlds.py) can train many small
    models in one process: importing torch costs more than a world's training.
    """
    log = (lambda *a, **k: None) if quiet else print
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    t0 = time.time()
    sents = read_sentences(data)
    words, wid = _vocab_of(sents, vocab)
    dev = []
    if dev_sents:
        dev = sents[-dev_sents:]
        sents = sents[:-dev_sents]
    wins = windows_of(sents, wid, ctx)
    log("corpus %d sentences, %d tokens; vocab %d; %d windows (%.0f s)"
        % (len(sents), sum(len(s) for s in sents), len(words), len(wins),
           time.time() - t0), flush=True)
    model = TinyGPT(len(words), d_model, n_layer, n_head, ctx)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    order = np.arange(len(wins))
    total = epochs * ((len(wins) + batch - 1) // batch)
    if steps:
        total = min(total, steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, 0.05 * total)) *
        (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))))
    step = 0
    run, run_n = 0.0, 0
    for ep in range(epochs):
        rng.shuffle(order)
        for k in range(0, len(order), batch):
            if steps and step >= steps:
                break
            chunk = [wins[j] for j in order[k:k + batch]]
            T = max(len(w) for w in chunk)
            x = torch.zeros(len(chunk), T, dtype=torch.long)
            y = torch.full((len(chunk), T), -100, dtype=torch.long)
            for i, w in enumerate(chunk):
                x[i, :len(w)] = torch.tensor(w)
                y[i, :len(w) - 1] = torch.tensor(w[1:])
            logits = model(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   y[:, :-1].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.item()) * len(chunk)
            run_n += len(chunk)
            step += 1
            if step % 50 == 0:
                log("step %d/%d  loss %.3f  %.0f s" % (step, total, run / run_n,
                                                       time.time() - t0), flush=True)
                run, run_n = 0.0, 0
        if steps and step >= steps:
            break
        log("epoch %d done, step %d (%.0f s)" % (ep + 1, step, time.time() - t0),
            flush=True)

    cfg = {"d_model": d_model, "n_layer": n_layer, "n_head": n_head,
           "ctx": ctx, "vocab": len(words), "corpus": os.path.basename(data),
           "sentences": len(sents), "tokens": int(sum(len(s) for s in sents)),
           "epochs": epochs, "steps": step, "batch": batch, "lr": lr,
           "seed": seed, "params": npar}
    info = export(model, cfg, words, out + ".nn", d_model)
    meta = {"config": cfg, "file": info, "seconds": round(time.time() - t0, 1)}
    if dev:
        mb = []
        model.eval()
        with torch.no_grad():
            for s in dev[:300]:
                ids = [wid.get(t, UNK) for t in s]
                seq = [BOS] + ids + [EOS]
                for start in range(0, len(seq) - 1, ctx - 1):
                    win = seq[start:start + ctx]
                    if len(win) >= 2:
                        mb.append(win)
            if mb:
                T = max(len(w) for w in mb)
                x = torch.zeros(len(mb), T, dtype=torch.long)
                for i, w in enumerate(mb):
                    x[i, :len(w)] = torch.tensor(w)
                lg = model(x[:, :-1])
                nats = 0.0
                n = 0
                for i, w in enumerate(mb):
                    l = lg[i, :len(w) - 1]
                    l = l - l.max(-1, keepdim=True).values
                    lse = torch.log(torch.exp(l).sum(-1))
                    tgt = torch.tensor(w[1:])
                    nats += float((lse - l[torch.arange(len(tgt)), tgt]).sum())
                    n += len(w) - 1
                meta["dev_ppl"] = math.exp(nats / n)
        log("dev ppl %.2f" % meta.get("dev_ppl", float("nan")), flush=True)
    with open(out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    log("wrote %s.nn: %d pages, %d params (%.1f kB f16), %.0f s"
        % (out, info["pages"], info["params"], info["param_bytes_f16"] / 1024,
           time.time() - t0), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=4000)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (0 = epochs)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-sents", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    train_one(a.data, a.out, vocab=a.vocab, d_model=a.d_model, n_layer=a.n_layer,
              n_head=a.n_head, ctx=a.ctx, batch=a.batch, epochs=a.epochs,
              steps=a.steps, lr=a.lr, wd=a.wd, seed=a.seed, dev_sents=a.dev_sents,
              threads=a.threads)


if __name__ == "__main__":
    main()
