"""Figures for the query-again paper: read every number from eval/, draw to figures/.

    python3 build/make_figures.py

Writes PDFs at the column widths of the paper: a full-width figure is 6.0 in, a
single-column one 2.86 in.  Colours are the paper's one accent (blue) and four
muted companions; the text face is the paper's Charter, where matplotlib can find
it, with STIX mathematics.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE = "#1F5C99"
TEAL = "#2A9D8F"
AMBER = "#D9822B"
PURPLE = "#7E5DA6"
GREY = "#6B7280"
INK = "#1A1A1A"
W = 6.0
CW = 2.86

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Bitstream Charter", "Charter", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.2,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def load(name):
    p = os.path.join(EVAL, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def _panel(ax, letter, x=0.02, y=0.98):
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, fontweight="bold", color=INK)


def fig_composition(seeds):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5))
    hs = [1, 2, 3]
    for obs, col in (("1.0", BLUE), ("0.8", TEAL), ("0.5", AMBER)):
        for deg, ls in (("2", "-"), ("3", "--")):
            e = seeds["composition"][deg][obs]["2"]
            m = [e[str(h)]["recall"]["mean"] for h in hs]
            lo = [e[str(h)]["recall"]["mean"] - e[str(h)]["recall"]["ci95"][0] for h in hs]
            hi = [e[str(h)]["recall"]["ci95"][1] - e[str(h)]["recall"]["mean"] for h in hs]
            a.errorbar(hs, m, yerr=[lo, hi], color=col, ls=ls, marker="o",
                       capsize=2, elinewidth=0.7, label="obs %s, $d=%s$" % (obs, deg))
    a.set_xticks(hs)
    a.set_xlabel("hops $h$")
    a.set_ylabel("recall of the gold set")
    a.set_ylim(-0.03, 1.06)
    a.set_title("beam 2, mean of 10 worlds (95% CI)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, handlelength=1.7,
             columnspacing=1.0, borderaxespad=0.0)
    _panel(a, "a")

    for beam, col in (("1", AMBER), ("2", BLUE), ("4", TEAL)):
        for deg, ls in (("2", "-"), ("3", "--")):
            e = seeds["composition"][deg]["1.0"][beam]
            m = [e[str(h)]["reads"]["mean"] for h in hs]
            lo = [e[str(h)]["reads"]["mean"] - e[str(h)]["reads"]["ci95"][0] for h in hs]
            hi = [e[str(h)]["reads"]["ci95"][1] - e[str(h)]["reads"]["mean"] for h in hs]
            b.errorbar(hs, m, yerr=[lo, hi], color=col, ls=ls, marker="o",
                       capsize=2, elinewidth=0.7, label="beam %s, $d=%s$" % (beam, deg))
    b.set_xticks(hs)
    b.set_xlabel("hops $h$")
    b.set_ylabel("page reads per query")
    b.set_title("all facts stated (obs 1.0)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, handlelength=1.7,
             columnspacing=1.0, borderaxespad=0.0)
    _panel(b, "b")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIG, "fig_composition.pdf"))
    plt.close(fig)


def fig_price(seeds, world):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.25))
    hs = [1, 2, 3]
    for deg, col in (("2", BLUE), ("3", AMBER)):
        for key, ls, lab in (("key_ratio", "-", "keys"), ("byte_ratio", "--", "bytes")):
            vals = [seeds["materialised"][deg][str(h)][key]["mean"] for h in hs]
            lo = [seeds["materialised"][deg][str(h)][key]["mean"]
                  - seeds["materialised"][deg][str(h)][key]["ci95"][0] for h in hs]
            hi = [seeds["materialised"][deg][str(h)][key]["ci95"][1]
                  - seeds["materialised"][deg][str(h)][key]["mean"] for h in hs]
            a.errorbar(hs, vals, yerr=[lo, hi], color=col, ls=ls, marker="o",
                       capsize=2, elinewidth=0.7,
                       label="%s, $d=%s$" % (lab, deg))
    a.set_yscale("log")
    a.set_xticks(hs)
    a.set_xlabel("depth $h$ of the materialised table")
    a.set_ylabel("size relative to the base table")
    a.set_title("storage of a table of compositions")
    a.legend(loc="upper left", handlelength=1.9, borderaxespad=0.2, ncol=2,
             columnspacing=0.8)
    a.set_ylim(0.8, a.get_ylim()[1] * 8)
    _panel(a, "a")

    rows = world["materialised"]["rows"]
    comp_reads = [r["comp_reads"] for r in rows]
    comp_beam = [r["comp_beam"] for r in rows]
    e2 = seeds["composition"]["2"]["1.0"]["4"]
    e2b = seeds["composition"]["2"]["1.0"]["2"]
    loop4 = [e2[str(h)]["reads"]["mean"] for h in hs]
    loop2 = [e2b[str(h)]["reads"]["mean"] for h in hs]
    b.plot(hs, loop2, color=GREY, ls="--", marker="s", label="loop, beam 2")
    b.plot(hs, loop4, color=BLUE, ls="-", marker="o", label="loop, beam 4")
    b.plot(hs, comp_reads, color=AMBER, ls="-", marker="^",
           label="one read, beam $2^h$")
    b.set_xticks(hs)
    b.set_xlabel("query depth $h$")
    b.set_ylabel("page reads per query")
    b.set_title("reads: loop against one read")
    b.set_ylim(0, max(max(loop4), max(comp_reads)) * 1.18)
    b.legend(loc="upper left", handlelength=1.9, borderaxespad=0.2)
    _panel(b, "b")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIG, "fig_price.pdf"))
    plt.close(fig)


def fig_controller(seeds):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.25))
    rhos = seeds["config"]["rhos"]
    x = np.arange(len(rhos))
    xt = ["%g" % r for r in rhos]
    for obs, col in (("0.5", AMBER), ("0.8", TEAL)):
        for stop, ls, mk in ((False, "-", "o"), (True, "--", "s")):
            tab = seeds["controller"]["tune"][obs]["table"]
            rd = [tab["rho=%.2f%s" % (r, "+stop" if stop else "")]["reads"] for r in rhos]
            rc = [tab["rho=%.2f%s" % (r, "+stop" if stop else "")]["recall"] for r in rhos]
            lab = "obs %s%s" % (obs, ", stop" if stop else "")
            a.plot(x, rd, color=col, ls=ls, marker=mk, label=lab)
            b.plot(x, rc, color=col, ls=ls, marker=mk, label=lab)
        ch = seeds["controller"]["chosen"][obs]
        rho = float(str(ch).split("=")[1].replace("+stop", ""))
        i = rhos.index(rho)
        for ax in (a, b):
            ax.axvline(i, color=(AMBER if obs == "0.5" else TEAL), lw=0.6, alpha=0.5)
    a.set_xticks(x)
    a.set_xticklabels(xt)
    a.set_xlabel(r"odds threshold $\rho$ ($\rho=0$: beam 2; $\rho=1$: beam 1)")
    a.set_ylabel("page reads per query (pooled over $h$)")
    a.set_title("reads, tuning worlds")
    a.legend(loc="lower left", handlelength=1.8, borderaxespad=0.2)
    _panel(a, "a")
    b.set_xticks(x)
    b.set_xticklabels(xt)
    b.set_xlabel(r"odds threshold $\rho$")
    b.set_ylabel("recall of the gold set")
    b.set_title("recall, tuning worlds")
    b.set_ylim(0, max(1.0, max(b.get_ylim()[1], 1.0)) * 1.02)
    b.legend(loc="upper left", handlelength=1.8, borderaxespad=0.2, ncol=2,
             columnspacing=0.9)
    _panel(b, "b")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIG, "fig_controller.pdf"))
    plt.close(fig)


def fig_calibration(cal):
    fig, ax = plt.subplots(figsize=(CW, 2.35))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=":")
    for obs, col, mk in (("0.8", TEAL, "o"), ("0.5", AMBER, "s")):
        t = cal["obs"][obs]
        bins = [bb for bb in t["bins"] if bb["n"] > 0]
        xs = [bb["conf"] for bb in bins]
        ys = [bb["acc"] for bb in bins]
        n = [bb["n"] for bb in bins]
        err = [np.sqrt(max(p * (1 - p), 1e-6) / k) for p, k in zip(ys, n)]
        ax.errorbar(xs, ys, yerr=err, color=col, marker=mk, ls="none", capsize=2,
                    elinewidth=0.7, label="obs %s ($n=%d$)" % (obs, t["n"]))
        for xx, yy, k in zip(xs, ys, n):
            if 0.45 <= xx < 0.55:
                ax.annotate("$n=%d$" % k, (xx, yy), textcoords="offset points",
                            xytext=(0, -11), ha="center", fontsize=6, color=col)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(-0.06, 1.12)
    ax.set_xlabel("top-1 mass of the state (bin mean)")
    ax.set_ylabel("accuracy (top-1 in the gold set)")
    ax.set_title("two-hop queries, beam 2, 20 worlds")
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_calibration.pdf"))
    plt.close(fig)


def fig_lm(cross, lm, loop):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.15))
    for shard, blocks, col, mk in (("00", ("A", "B"), BLUE, ("o", "s")),
                                   ("01", ("A", "B"), AMBER, ("o", "s"))):
        d = cross["shard_" + shard]
        xs = [r["tokens"] / 1e6 for r in d["arms"]]
        for blk, m in zip(blocks, mk):
            ys = [r["test"][blk]["ppl"] for r in d["arms"]]
            a.plot(xs, ys, color=col, ls="-" if blk == "A" else "--", marker=m,
                   label="shard %s, block %s" % (shard, blk))
    a.set_xticks([1, 2, 4])
    a.set_xlabel("training tokens (millions)")
    a.set_ylabel("test perplexity")
    a.set_title("perplexity against corpus size")
    _panel(a, "a")

    br = lm["breakdown_largest_arm"]
    order = ["trigram_backoff", "trigram_hit", "bigram_hit", "bigram_backoff", "unk"]
    names = ["tri back-off", "tri hit", "bi hit", "bi back-off", "unk"]
    y = np.arange(len(order))
    tok = [100 * br[k]["share"] for k in order]
    nat = [100 * br[k]["share_of_nats"] for k in order]
    b.barh(y + 0.18, tok, height=0.34, color=BLUE, label="share of tokens")
    b.barh(y - 0.18, nat, height=0.34, color=AMBER, label="share of nats")
    b.set_yticks(y)
    b.set_yticklabels(names)
    b.invert_yaxis()
    b.set_xlabel("per cent (4M arm, block A)")
    b.set_title("where the nats go")
    b.legend(loc="lower right", handlelength=1.3, borderaxespad=0.2)
    _panel(b, "c" if False else "b")

    basins = loop["largest_basins"][:5]
    labels = [" ".join(x["cycle"]) for x in basins]
    share = [100 * x["basin_share"] for x in basins]
    yy = np.arange(len(basins))
    c.barh(yy, share, height=0.55, color=[GREY if i else PURPLE for i in yy])
    c.set_xscale("log")
    c.set_yticks(yy)
    c.set_yticklabels(labels)
    c.invert_yaxis()
    c.set_xlabel("share of the vocabulary (%)")
    c.set_title("basins of the unanchored map")
    c.set_xlim(1e-4, 3e2)
    _panel(c, "c")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_lm.pdf"))
    plt.close(fig)


def fig_nn(seeds, nnw):
    """The count table against the learned read-out on the same worlds."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.4))
    hs = [1, 2, 3]
    for src, name, col, marker in ((seeds, "count table", BLUE, "o"),
                                   (nnw, "learned read-out", AMBER, "s")):
        for obs, ls in (("1.0", "-"), ("0.5", "--")):
            e = src["composition"]["2"][obs]["2"]
            m = [e[str(h)]["recall"]["mean"] for h in hs]
            lo = [e[str(h)]["recall"]["mean"] - e[str(h)]["recall"]["ci95"][0] for h in hs]
            hi = [e[str(h)]["recall"]["ci95"][1] - e[str(h)]["recall"]["mean"] for h in hs]
            a.errorbar(hs, m, yerr=[lo, hi], color=col, ls=ls, marker=marker,
                       capsize=2, elinewidth=0.7,
                       label="%s, obs %s" % (name, obs))
            r = [e[str(h)]["reads"]["mean"] for h in hs]
            b.plot(hs, r, color=col, ls=ls, marker=marker,
                   label="%s, obs %s" % (name, obs))
    a.set_xticks(hs)
    a.set_xlabel("hops $h$")
    a.set_ylabel("recall of the gold set")
    a.set_ylim(-0.03, 1.06)
    a.set_title("beam 2, $d=2$, mean of 10 worlds (95% CI)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, handlelength=1.7,
             columnspacing=0.9, borderaxespad=0.0)
    _panel(a, "a")
    b.set_yscale("log")
    b.set_xticks(hs)
    b.set_xlabel("hops $h$")
    b.set_ylabel("page reads per query")
    b.set_title("the price of a hop, cold (cache 0)")
    b.legend(loc="upper left", handlelength=1.7, borderaxespad=0.2, ncol=1)
    _panel(b, "b")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIG, "fig_nn.pdf"))
    plt.close(fig)


def main():
    seeds = load("seeds.json")
    world = load("world.json")
    cal = load("calibration.json")
    cross = load("lm_cross.json")
    lm = load("lm.json")
    loop = load("lm_loop.json")
    done = []
    if seeds:
        fig_composition(seeds)
        done.append("fig_composition.pdf")
        if world:
            fig_price(seeds, world)
            done.append("fig_price.pdf")
        fig_controller(seeds)
        done.append("fig_controller.pdf")
    if cal:
        fig_calibration(cal)
        done.append("fig_calibration.pdf")
    if cross and lm and loop and "shard_00" in cross and "shard_01" in cross:
        fig_lm(cross, lm, loop)
        done.append("fig_lm.pdf")
    nnw = load("nn_world.json")
    if seeds and nnw and nnw.get("composition"):
        fig_nn(seeds, nnw)
        done.append("fig_nn.pdf")
    print("figures:", ", ".join(done) if done else "none (run the eval scripts first)")


if __name__ == "__main__":
    main()
