#!/usr/bin/env python3
"""Gates on the manuscript: structure, citations, labels, and every headline number.

    python3 build/check_manuscript.py

The numbers gate is the important one.  Each value the paper quotes is read back
from the eval/ file that wrote it, formatted the way the paper prints it, and
required to appear in the manuscript; a number cannot drift from its log without
the build failing.  Exit status is nonzero on any failure.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
EVAL = ROOT / "eval"
BANNED = ["TODO", "PLACEHOLDER", "lorem ipsum", "Mavis", "MiniMax", "ChatGPT",
          "as an AI", "XXX", "FIXME"]


def load(name):
    return json.load(open(EVAL / name))


def thin(n):
    s = "%d" % n
    out = []
    while len(s) > 3:
        out.insert(0, s[-3:])
        s = s[:-3]
    out.insert(0, s)
    return r"\,".join(out)


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in text.splitlines())


def count_words(text):
    t = strip_comments(text)
    t = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", t, flags=re.S)
    t = re.sub(r"\\begin\{Verbatim\}.*?\\end\{Verbatim\}", " ", t, flags=re.S)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", " ", t)
    t = re.sub(r"\\(label|ref|eqref|cite|includegraphics|input|url|code|hspace)\*?"
               r"(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[\${}^_~&\\]", " ", t)
    return len(re.findall(r"[A-Za-z][A-Za-z'\-]+", t))


def expected_numbers():
    """(label, string that must appear) pairs, each read from an eval/ file."""
    need = []
    seeds = load("seeds.json")
    comp = seeds["composition"]
    cal = load("calibration.json")
    lm = load("lm.json")
    cross = load("lm_cross.json")
    loop = load("lm_loop.json")
    world = load("world.json")
    top1 = load("controller_top1.json")

    def c3(x):
        return "%.3f" % x

    def c2(x):
        return "%.2f" % x

    def c1(x):
        return "%.1f" % x

    def comp_check(deg, obs, beam, h, field, fmt, tag=""):
        v = comp[deg][obs][beam][h][field]["mean"]
        need.append(("%s %s/%s/%s h=%s %s%s" % (field, deg, obs, beam, h, tag, fmt),
                     fmt(v)))

    for h in ("1", "2", "3"):
        comp_check("2", "1.0", "2", h, "recall", c3)
        comp_check("2", "1.0", "2", h, "reads", c1)
        comp_check("3", "1.0", "4", h, "recall", c3)
        comp_check("3", "1.0", "4", h, "reads", c1)
    for h in ("1", "2", "3"):
        comp_check("2", "0.8", "2", h, "recall", c3)
        comp_check("2", "0.5", "2", h, "recall", c3)
        for nm in ("recall", "reads"):
            comp_check("3", "0.8", "4", h, nm, c3 if nm != "reads" else c1)
            comp_check("3", "0.5", "4", h, nm, c3 if nm != "reads" else c1)
            comp_check("3", "0.5", "2", h, nm, c3 if nm != "reads" else c1)
        if h in ("1", "3"):
            for nm in ("top_in_gold",):
                comp_check("3", "0.8", "4", h, nm, c3)
                comp_check("3", "0.5", "4", h, nm, c3)
                comp_check("3", "0.5", "2", h, nm, c3)
    # the cells the text and the big table name one by one
    for (deg, obs, beam, h, field, fmt) in [
            ("2", "1.0", "1", "1", "recall", c3), ("2", "1.0", "1", "2", "recall", c3),
            ("2", "1.0", "1", "3", "recall", c3),
            ("2", "1.0", "1", "2", "reads", c1), ("2", "1.0", "1", "3", "reads", c1),
            ("2", "1.0", "4", "3", "reads", c1), ("2", "1.0", "4", "3", "top_in_gold", c3),
            ("2", "0.8", "4", "3", "reads", c1), ("2", "0.8", "4", "3", "top_in_gold", c3),
            ("2", "0.8", "2", "3", "top_in_gold", c3),
            ("3", "1.0", "2", "1", "recall", c3), ("3", "1.0", "2", "2", "recall", c3),
            ("3", "1.0", "2", "3", "recall", c3),
            ("3", "1.0", "2", "3", "reads", c1), ("3", "0.8", "4", "1", "reads", c1),
            ("3", "0.8", "4", "2", "reads", c1)]:
        comp_check(deg, obs, beam, h, field, fmt)
    # confidence intervals quoted in the prose
    need.append(("pooled reads d2 obs1.0 beam2", c1(comp["2"]["1.0"]["2"]["pooled"]["reads"]["mean"])))
    for h, lo, hi in (("1", 0.768, 0.814), ("2", 0.587, 0.645), ("3", 0.471, 0.532)):
        e = comp["2"]["0.8"]["2"][h]["recall"]["ci95"]
        need.append(("obs0.8 h=%s lo" % h, c3(e[0])))
        need.append(("obs0.8 h=%s hi" % h, c3(e[1])))
    for h, lo, hi in (("1", 0.435, 0.493), ("2", 0.212, 0.262), ("3", 0.105, 0.139)):
        e = comp["2"]["0.5"]["2"][h]["recall"]["ci95"]
        need.append(("obs0.5 h=%s lo" % h, c3(e[0])))
        need.append(("obs0.5 h=%s hi" % h, c3(e[1])))
    # materialised table sizes
    mat = seeds["materialised"]
    need.append(("d2 h2 keys ratio", c2(mat["2"]["2"]["key_ratio"]["mean"])))
    need.append(("d2 h3 keys ratio", c2(mat["2"]["3"]["key_ratio"]["mean"])))
    need.append(("d2 h2 keys lo", c2(mat["2"]["2"]["key_ratio"]["ci95"][0])))
    need.append(("d2 h3 keys hi", c2(mat["2"]["3"]["key_ratio"]["ci95"][1])))
    need.append(("d2 h2 bytes ratio", c2(mat["2"]["2"]["byte_ratio"]["mean"])))
    need.append(("d2 h3 bytes ratio", c2(mat["2"]["3"]["byte_ratio"]["mean"])))
    for h in ("2", "3"):
        need.append(("d3 h%s keys ratio" % h, c2(mat["3"][h]["key_ratio"]["mean"])))
        need.append(("d3 h%s bytes ratio" % h, c2(mat["3"][h]["byte_ratio"]["mean"])))
    # more corpus
    mc = seeds["more_corpus"]
    need.append(("more corpus one read", c3(mc["one_hop"]["mean"])))
    need.append(("more corpus one read hi", c3(mc["one_hop"]["ci95"][1])))
    need.append(("more corpus loop", c3(mc["compose"]["mean"])))
    need.append(("more corpus loop hi", c3(mc["compose"]["ci95"][1])))
    need.append(("more corpus reads", c1(mc["compose_reads"]["mean"])))
    # controller held out
    ho = seeds["controller"]["heldout"]
    for obs, deg, key in (("0.5", "2", "delta_reads"), ("0.5", "3", "delta_reads"),
                          ("0.8", "2", "delta_reads"), ("0.8", "3", "delta_reads")):
        d = ho[obs][key][deg]
        need.append(("controller %s d%s delta" % (obs, deg), "%.2f" % d["mean"]))
        need.append(("controller %s d%s delta lo" % (obs, deg), "%.2f" % d["ci95"][0]))
        need.append(("controller %s d%s delta hi" % (obs, deg), "%.2f" % d["ci95"][1]))
    for obs, deg in (("0.5", "2"), ("0.5", "3"), ("0.8", "2"), ("0.8", "3"),
                     ("1.0", "2"), ("1.0", "3")):
        for pol in ("beam2", "chosen"):
            need.append(("controller %s d%s %s pooled" % (obs, deg, pol),
                         c1(ho[obs][pol][deg]["pooled"]["reads"])))
        need.append(("controller %s d%s h3 beam2" % (obs, deg), c1(ho[obs]["beam2"][deg]["3"]["reads"])))
        need.append(("controller %s d%s h3 chosen" % (obs, deg), c1(ho[obs]["chosen"][deg]["3"]["reads"])))
        need.append(("controller %s d%s recall" % (obs, deg), c3(ho[obs]["beam2"][deg]["pooled"]["recall"])))
    # top-1 after the controller
    for obs, deg, h in (("0.5", "2", "h3"), ("0.5", "2", "h1"), ("0.8", "2", "h3")):
        for pol in ("beam2", "chosen"):
            need.append(("top1 %s d%s %s %s" % (obs, deg, pol, h),
                         c3(top1["obs"][obs][pol][deg][h]["mean"])))
    # tuning grid
    tune = seeds["controller"]["tune"]
    for obs, pol, fmt in [("1.0", "rho=0.00", c2), ("1.0", "rho=1.00", c2),
                          ("0.8", "rho=0.00", c2), ("0.8", "rho=0.10", c2),
                          ("0.5", "rho=0.00", c2), ("0.5", "rho=0.20", c2),
                          ("0.5", "rho=0.50", c2), ("0.5", "rho=1.00", c2),
                          ("0.8", "rho=0.00+stop", c2), ("0.8", "rho=0.10+stop", c2),
                          ("0.5", "rho=0.00+stop", c2), ("0.5", "rho=0.20+stop", c2)]:
        need.append(("tune %s %s" % (obs, pol), fmt(tune[obs]["table"][pol]["reads"])))
    need.append(("tune obs1.0 recall rho=0",
                 c3(tune["1.0"]["table"]["rho=0.00"]["recall"])))
    need.append(("tune obs1.0 recall rho=1",
                 c3(tune["1.0"]["table"]["rho=1.00"]["recall"])))
    need.append(("tune obs0.5 recall rho=0",
                 c3(tune["0.5"]["table"]["rho=0.00"]["recall"])))
    need.append(("tune obs0.5 recall rho=1",
                 c3(tune["0.5"]["table"]["rho=1.00"]["recall"])))
    # calibration
    for obs in ("0.8", "0.5"):
        t = cal["obs"][obs]
        need.append(("calibration acc %s" % obs, c3(t["acc"])))
        need.append(("calibration ece %s" % obs, c3(t["ece"])))
        mid = [b for b in t["bins"] if b["lo"] == 0.45][0]
        need.append(("calibration tie acc %s" % obs, c3(mid["acc"])))
        need.append(("calibration tie n %s" % obs, "%d" % mid["n"]))
    # world.json: sizes, one-read table, misses, more corpus
    base = world["materialised"]["base"]
    need.append(("base keys", thin(base["ctx_keys"])))
    need.append(("base bytes", thin(base["bytes"])))
    for row in world["materialised"]["rows"]:
        need.append(("composed keys h%s" % row["hops"], thin(row["comp"]["ctx_keys"])))
        need.append(("composed bytes h%s" % row["hops"], thin(row["comp"]["bytes"])))
        need.append(("one read h%s" % row["hops"], c1(row["comp_reads"])))
        need.append(("loop beam4 h%s" % row["hops"], c1(row["loop_reads"])))
    need.append(("misses", "%d" % world["misses"]["n_missing"]))
    need.append(("contexts", "%d" % world["misses"]["n_contexts"]))
    for r in world["more_corpus"]:
        need.append(("one-hop recall obs %s" % r["obs"], c3(r["one_hop_recall"])))
        need.append(("loop recall obs %s" % r["obs"], c3(r["loop_recall"])))
    # the language-model arm
    for row in lm["scaling"]:
        need.append(("lm ppl %d" % row["tokens"], c2(row["ppl"])))
        need.append(("lm keys %d" % row["tokens"], thin(row["build"]["ctx_keys"])))
        need.append(("lm reads/token %d" % row["tokens"], c2(row["reads_per_token_cached"])))
        need.append(("lm MB %d" % row["tokens"], "%.1f" % (row["build"]["bytes"] / 1e6)))
    ab = lm["ablation_1m"]
    need.append(("ablation mixture", c2(ab["ppl_mixture"])))
    need.append(("ablation bigram", c2(ab["ppl_bigram_interp"])))
    need.append(("ablation unigram", c2(ab["ppl_unigram"])))
    need.append(("ablation oov", "%.1f" % (100 * ab["oov_rate"])))
    need.append(("ablation weights L3", c2(ab["mixture_weights"][0])))
    need.append(("ablation weights L2", c2(ab["mixture_weights"][1])))
    need.append(("ablation D3", c2(ab["disc"][0])))
    need.append(("ablation D2", c2(ab["disc"][1])))
    br = lm["breakdown_largest_arm"]
    for k in ("trigram_backoff", "trigram_hit", "bigram_hit", "bigram_backoff", "unk"):
        need.append(("nats share %s" % k, "%.1f" % (100 * br[k]["share_of_nats"])))
        need.append(("token share %s" % k, "%.1f" % (100 * br[k]["share"])))
        need.append(("nats/token %s" % k, c3(br[k]["nats_per_token"])))
    # the second shard and the second block
    for shard in ("shard_00", "shard_01"):
        d = cross[shard]
        need.append(("lm %s cold" % shard, c1(d["cold_reads_per_token_4m_A"])))
        for arm in d["arms"]:
            for blk in ("A", "B"):
                t = arm["test"][blk]
                need.append(("lm %s %dM %s ppl" % (shard, arm["tokens"] // 1000000, blk), c2(t["ppl"])))
            need.append(("lm %s %dM reads" % (shard, arm["tokens"] // 1000000),
                         c2(arm["test"]["A"]["reads_per_token_cached"])))
            need.append(("lm %s %dM oov" % (shard, arm["tokens"] // 1000000),
                         "%.1f" % (100 * arm["test"]["A"]["oov_rate"])))
        for blk in ("A", "B"):
            need.append(("lm %s block %s tokens" % (shard, blk), thin(d["blocks"][blk]["tokens"])))
            need.append(("lm %s block %s start" % (shard, blk), thin(d["blocks"][blk]["start"])))
    need.append(("lm shard_00 stream sentences", thin(cross["shard_00"]["stream_sentences"])))
    # the unanchored map
    need.append(("loop cycles", "%d" % loop["cycles"]))
    need.append(("loop max cycle", "%d" % loop["max_cycle"]))
    need.append(("loop max transient", "%d" % loop["max_transient"]))
    need.append(("loop mean transient", c2(loop["mean_transient"])))
    need.append(("loop vocab", thin(loop["nodes"])))
    need.append(("loop basin share", c2(100 * loop["largest_basins"][0]["basin_share"])))
    need.append(("loop basin size", thin(loop["largest_basins"][0]["basin"])))
    need.append(("loop special argmax", "%.1f" % (100 * loop["special_argmax_fraction"])))
    need.append(("loop reads/step", c2(loop["reads_per_step"])))
    # overlaps
    ov = load("lm_overlap.json")
    for shard in ("shard_00", "shard_01"):
        d = ov[shard]
        for blk in ("A", "B"):
            need.append(("overlap %s %s" % (shard, blk), "%d" % d["blocks"][blk]["in_train_article"]))
    # the knowledge-graph arm
    kgf = os.path.join(EVAL, "kg.json")
    if os.path.exists(kgf):
        kg = load("kg.json")
        cfg = kg["config"]
        need.append(("kg entities", thin(cfg["entities"])))
        need.append(("kg relations", "%d" % cfg["relations"]))
        need.append(("kg triples", thin(cfg["triples"])))
        need.append(("kg out-degree mean", c1(cfg["degree"]["mean"])))
        need.append(("kg out-degree max", thin(cfg["degree"]["max_out"])))
        need.append(("kg in-degree max", thin(cfg["degree"]["max_in"])))
        pr = kg["price"]
        need.append(("kg base keys", thin(pr["base_keys"])))
        need.append(("kg base rows", thin(pr["base_rows"])))
        need.append(("kg full two-hop paths", thin(pr["full_two_hop_paths"])))
        for hop in ("2", "3"):
            b = pr["by_hop"][hop]
            need.append(("kg price h%s keys" % hop, thin(b["keys"])))
            need.append(("kg price h%s rows" % hop, thin(b["rows"])))
            need.append(("kg price h%s chains" % hop, "%d" % b["distinct_chains_in_queries"]))
            need.append(("kg price h%s key ratio" % hop, c3(b["key_ratio_vs_base"])))
            need.append(("kg price h%s row ratio" % hop, c1(b["row_ratio_vs_base"])))
        top2 = pr["by_hop"]["2"]["top_chains"][0]
        for t in pr["by_hop"]["2"]["top_chains"]:
            if t["rows"] == 1632667:
                top2 = t
        need.append(("kg chain rows", thin(top2["rows"])))
        need.append(("kg chain keys", thin(top2["keys"])))
        g = kg["gold"]
        for hop in ("1", "2", "3"):
            e = g[hop]
            need.append(("kg gold mean h%s" % hop,
                         c3(e["mean"]) if hop == "1" else c2(e["mean"])))
            need.append(("kg gold median h%s" % hop,
                         "%d" % e["median"] if float(e["median"]).is_integer()
                         else "%.1f" % e["median"]))
            need.append(("kg gold max h%s" % hop, thin(e["max"])))
            need.append(("kg gold ceil b2 h%s" % hop, c3(e["ceil"]["2"])))
            if hop in ("2", "3"):
                need.append(("kg gold ceil b1 h%s" % hop, c3(e["ceil"]["1"])))
        need.append(("kg gold ceil b4 h1", c3(g["1"]["ceil"]["4"])))
        for obs in ("1.0", "0.8", "0.5"):
            res = kg["obs"][obs]
            comp = res["composition"]
            beams_quoted = ("1", "2", "4") if obs == "1.0" else ("2",)
            for beam in beams_quoted:
                for hop in ("1", "2", "3"):
                    e = comp[beam][hop]
                    need.append(("kg obs%s beam%s h%s recall" % (obs, beam, hop), c3(e["recall"])))
                    need.append(("kg obs%s beam%s h%s reads" % (obs, beam, hop), c1(e["reads"])))
                if beam == "2":
                    need.append(("kg obs%s pooled n" % obs, "%d" % comp["2"]["pooled"]["n"]))
                if beam == "2":
                    need.append(("kg obs%s beam%s pooled recall" % (obs, beam),
                                 c3(comp[beam]["pooled"]["recall"])))
                    need.append(("kg obs%s beam%s pooled reads" % (obs, beam),
                                 c1(comp[beam]["pooled"]["reads"])))
            ctrl = res["controller"]
            if obs == "1.0":
                for key in ("rho=0.00", "rho=0.50", "rho=0.50+stop", "rho=1.00",
                            "rho=1.00+stop"):
                    need.append(("kg ctrl obs%s %s reads" % (obs, key),
                                 c1(ctrl[key]["pooled"]["reads"])))
                    need.append(("kg ctrl obs%s %s recall" % (obs, key),
                                 c3(ctrl[key]["pooled"]["recall"])))
                need.append(("kg ctrl obs%s done fixed" % obs,
                             c2(ctrl["rho=0.00"]["pooled"]["done"])))
                need.append(("kg ctrl obs%s done stop" % obs,
                             c2(ctrl["rho=0.00+stop"]["pooled"]["done"])))
                base_r = ctrl["rho=0.00"]["pooled"]["reads"]
                stop_r = ctrl["rho=0.50+stop"]["pooled"]["reads"]
                base_c = ctrl["rho=0.00"]["pooled"]["recall"]
                stop_c = ctrl["rho=0.50+stop"]["pooled"]["recall"]
                need.append(("kg gate save pct", "%.1f" % (100 * (base_r - stop_r) / base_r)))
                need.append(("kg gate cost pct", "%.1f" % (100 * (base_c - stop_c) / base_c)))
            if obs == "1.0":
                cal = res["calibration"]
                for hop in ("1", "2", "3"):
                    need.append(("kg calib obs%s h%s acc" % (obs, hop), c3(cal[hop]["acc"])))
                    need.append(("kg calib obs%s h%s conf" % (obs, hop), c3(cal[hop]["conf"])))
            if obs in ("0.8", "0.5"):
                mp = res["miss_prior"]
                need.append(("kg miss obs%s asked" % obs, "%d" % mp["asked"]))
                need.append(("kg miss obs%s missing" % obs, "%d" % mp["missing_contexts"]))
                need.append(("kg miss obs%s frac" % obs,
                             "%.1f" % (100 * mp["fraction_missing"])))
                need.append(("kg miss obs%s prior" % obs, "%d" % mp["top_is_relation_word"]))
                need.append(("kg miss obs%s prior frac" % obs,
                             "%.1f" % (100 * mp["fraction_prior_on_miss"])))
                need.append(("kg obs%s dropped" % obs,
                             "%d" % res.get("queries_dropped_unknown", 0)))
    # the learned read-out on text
    nnf = os.path.join(EVAL, "nn_lm.json")
    if os.path.exists(nnf):
        nn = load("nn_lm.json")
        cfg = nn["model"]["config"]
        need.append(("nn vocab", thin(cfg["vocab"])))
        need.append(("nn context", "%d" % (cfg["ctx"] - 1)))
        need.append(("nn epochs", "%d" % cfg["epochs"]))
        need.append(("nn steps", "%d" % cfg["steps"]))
        need.append(("nn params", thin(nn["model"]["params"])))
        need.append(("nn pages", "%d" % nn["model"]["pages"]))
        need.append(("nn bytes", thin(nn["model"]["bytes"])))
        for blk in ("A", "B"):
            need.append(("nn block %s ppl" % blk, c2(nn["blocks"][blk]["ppl"])))
        need.append(("nn oov A", "%.1f" % (100 * nn["blocks"]["A"]["oov_rate"])))
        need.append(("nn reads block A", c2(nn["blocks"]["A"]["reads_per_token"])))
        need.append(("nn cold stream reads/token", c1(nn["cold_stream"]["reads_per_token"])))
        need.append(("nn stream ppl", c2(nn["cold_stream"]["ppl"])))
        need.append(("nn slice tokens", thin(nn["slice"]["tokens"])))
        need.append(("nn slice full ppl", c2(nn["slice"]["ppl_full_context"])))
        for c in nn["cache_sweep"]["caches"]:
            i = nn["cache_sweep"]["caches"].index(c)
            if c == 0:
                need.append(("nn cache0 model reads", c2(nn["cache_sweep"]["neural"][i]["reads_per_token"])))
                need.append(("nn cache0 table reads", c2(nn["cache_sweep"]["table"][i]["reads_per_token"])))
            if c == 4096:
                need.append(("nn cache4096 table reads",
                             c2(nn["cache_sweep"]["table"][i]["reads_per_token"])))
        lp = nn["loop"]
        need.append(("nn loop nodes", thin(lp["nodes"])))
        need.append(("nn loop cycles", "%d" % lp["cycles"]))
        need.append(("nn loop basin", c2(100 * lp["largest_basins"][0]["basin_share"])))
        need.append(("nn loop max transient", "%d" % lp["max_transient"]))
        need.append(("nn loop mean transient", c2(lp["mean_transient"])))
        need.append(("nn loop special", "%.1f" % (100 * lp["special_argmax_fraction"])))
        cal = nn["calibration"]
        need.append(("nn calib n", thin(cal["n"])))
        need.append(("nn calib acc", c3(cal["acc"])))
        need.append(("nn calib conf", c3(cal["conf"])))
        need.append(("nn calib ece", c3(cal["ece"])))
        need.append(("count cold 1M", c2(lm["test"]["reads_per_token_cold"])))
        need.append(("count pages 1M", thin(lm["scaling"][0]["build"]["pages"])))
        need.append(("count vocab", thin(lm["protocol"]["vocab"])))
        if nn["model"].get("dev_ppl"):
            need.append(("nn dev ppl", c2(nn["model"]["dev_ppl"])))
    # the kNN index on the learned read-out
    knf = os.path.join(EVAL, "knn_lm.json")
    if os.path.exists(knf):
        kn = load("knn_lm.json")
        im = kn["index_meta"]
        need.append(("knn keys", thin(im["keys"])))
        need.append(("knn dim", "%d" % im["dim"]))
        need.append(("knn lists", "%d" % im["nlist"]))
        need.append(("knn pages", thin(im["pages"])))
        need.append(("knn MB", "%.1f" % (im["bytes"] / 1e6)))
        need.append(("knn k", "%d" % kn["k"]))
        for np_ in ("1", "4"):
            dv = kn["nprobe"][np_]["dev"]
            te = kn["nprobe"][np_]["test"]
            need.append(("knn dev tokens", thin(dv["tokens"])))
            need.append(("knn dev ppl lam0 %s" % np_, c2(dv["ppl"]["lam=0.00,tau=0.05"])))
            need.append(("knn dev ppl lam10 %s" % np_, c2(dv["ppl"]["lam=0.10,tau=0.05"])))
            need.append(("knn test tokens", thin(te["tokens"])))
            need.append(("knn test ppl %s" % np_, c2(te["ppl_knn"])))
            need.append(("knn index reads %s" % np_, c1(te["index_reads_per_token"])))
        need.append(("knn dev ppl lam25", c2(kn["nprobe"]["1"]["dev"]["ppl"]["lam=0.25,tau=0.05"])))
        need.append(("knn dev ppl lam50", c2(kn["nprobe"]["1"]["dev"]["ppl"]["lam=0.50,tau=0.05"])))
        need.append(("knn test slices", "%d" % 300))
    # parity of the two forward passes
    paf = os.path.join(EVAL, "nn_parity.json")
    if os.path.exists(paf):
        pa = load("nn_parity.json")
        need.append(("parity logit diff", "%.4f" % pa["max_logit_diff"]))
        need.append(("parity prob diff", "%.5f" % pa["max_prob_diff"]))
    # the learned read-out on the relational worlds
    nnwf = os.path.join(EVAL, "nn_world.json")
    if os.path.exists(nnwf):
        nnw = load("nn_world.json")
        m0 = nnw["worlds"][0]["model"]
        need.append(("nnw pages", "%d" % m0["pages"]))
        need.append(("nnw params", thin(m0["params"])))
        need.append(("nnw param bytes", thin(m0["param_bytes"])))
        need.append(("nnw vocab", "%d" % m0["vocab"]))
        need.append(("nnw tensor pages per call", "%d" % (m0["pages"] - 2)))
        for deg in ("2", "3"):
            for obs in ("1.0", "0.5"):
                e = nnw["composition"][deg][obs]["2"]
                for h in ("1", "2", "3"):
                    need.append(("nnw comp d%s obs%s h%s recall" % (deg, obs, h),
                                 c3(e[h]["recall"]["mean"])))
                    need.append(("nnw comp d%s obs%s h%s reads" % (deg, obs, h),
                                 c1(e[h]["reads"]["mean"])))
        for deg in ("2", "3"):
            e = nnw["composition"][deg]["1.0"]["2"]
            for h in ("1", "2", "3"):
                need.append(("nnw top1 d%s h%s" % (deg, h), c3(e[h]["top_in_gold"]["mean"])))
        for obs in ("0.8", "0.5"):
            for deg in ("2", "3"):
                e = nnw["composition"][deg][obs]["2"]
                for h in ("1", "2", "3"):
                    need.append(("nnw comp d%s obs%s h%s recall" % (deg, obs, h),
                                 c3(e[h]["recall"]["mean"])))
        for obs in ("0.8", "0.5"):
            e = nnw["composition"]["2"][obs]["2"]
            for h in ("1", "3"):
                need.append(("nnw top1 d2 obs%s h%s" % (obs, h),
                             c3(e[h]["top_in_gold"]["mean"])))
        # calibration
        for obs, ece in (("1.0", "0.700"), ("0.8", "0.507"), ("0.5", "0.259")):
            c = nnw["calibration"][obs]
            need.append(("nnw calib obs%s ece" % obs, c3(c["ece"])))
            need.append(("nnw calib obs%s n" % obs, thin(c["n"])))
        for obs in ("1.0", "0.5"):
            c = nnw["calibration"][obs]
            need.append(("nnw calib obs%s acc" % obs, c3(c["acc"])))
            need.append(("nnw calib obs%s conf" % obs, c3(c["conf"])))
        for idx in (1, 3, 4):
            b = nnw["calibration"]["0.5"]["bins"][idx]
            need.append(("nnw calib bin%s conf" % idx, c3(b["conf"])))
            need.append(("nnw calib bin%s acc" % idx, c3(b["acc"])))
            need.append(("nnw calib bin%s n" % idx, "%d" % b["n"]))
        # the stop rule on the learned arm
        for deg in ("2", "3"):
            need.append(("nnw done stop d%s" % deg,
                         "%.3f" % nnw["controller"][deg]["0.5"]["rho=0.00+stop"]["pooled"]["done"]["mean"]))
        need.append(("nnw done fixed d2",
                     "%.3f" % nnw["controller"]["2"]["0.5"]["rho=0.00"]["pooled"]["done"]["mean"]))
        nncf = os.path.join(EVAL, "nn_world_controller.json")
        if os.path.exists(nncf):
            nc = load("nn_world_controller.json")
            for obs in ("1.0", "0.8", "0.5"):
                h = nc["obs"][obs]["heldout"]
                for deg in ("2", "3"):
                    for pol in ("beam2", "chosen"):
                        need.append(("nnw ctrl obs%s d%s %s pooled recall" % (obs, deg, pol),
                                     c3(h[pol][deg]["pooled"]["recall"])))
                        need.append(("nnw ctrl obs%s d%s %s pooled reads" % (obs, deg, pol),
                                     c1(h[pol][deg]["pooled"]["reads"])))
                        need.append(("nnw ctrl obs%s d%s %s h3 reads" % (obs, deg, pol),
                                     c1(h[pol][deg]["3"]["reads"])))
                    d = h["delta_reads"][deg]
                    need.append(("nnw ctrl obs%s d%s delta" % (obs, deg), "%.2f" % d["mean"]))
                    need.append(("nnw ctrl obs%s d%s delta lo" % (obs, deg), "%.2f" % d["ci95"][0]))
                    need.append(("nnw ctrl obs%s d%s delta hi" % (obs, deg), "%.2f" % d["ci95"][1]))
                # the percentages the text derives from the paired differences
                for deg in ("2", "3"):
                    d = h["delta_reads"][deg]
                    base = h["beam2"][deg]["pooled"]["reads"]
                    if obs == "0.8":
                        need.append(("nnw ctrl obs%s d%s save pct" % (obs, deg),
                                     "%d\\%%" % round(100 * -d["mean"] / base)))
            t5 = nc["obs"]["0.5"]["tune"]["table"]
            need.append(("nnw tune obs0.5 rho0 reads", c1(t5["rho=0.00"]["reads"])))
            need.append(("nnw tune obs0.5 rho0 recall", c3(t5["rho=0.00"]["recall"])))
            need.append(("nnw tune obs0.5 rho01 reads", c1(t5["rho=0.01"]["reads"])))
            need.append(("nnw tune obs0.5 rho01 recall", c3(t5["rho=0.01"]["recall"])))
            need.append(("nnw tune obs0.5 rho01 loss pct",
                         "%.1f\\%%" % (100 * (t5["rho=0.00"]["recall"]
                                              - t5["rho=0.01"]["recall"])
                                       / t5["rho=0.00"]["recall"])))
    return need


def main():
    files = sorted(PAPER.glob("*.tex"))
    texts = {f.name: f.read_text() for f in files}
    body = "\n".join(v for k, v in texts.items() if k != "refs.tex")
    fails = []
    if not (PAPER / "refs.tex").exists():
        fails.append("paper/refs.tex missing")
    for name in ["main.tex", "abstract.tex", "identity.tex", "refs.tex", "appendix.tex",
                 "sec1_introduction.tex", "sec2_setting.tex", "sec3_testbeds.tex",
                 "sec4_world.tex", "sec5_nn.tex", "sec6_kg.tex", "sec7_controller.tex",
                 "sec8_lm.tex", "sec9_why.tex", "sec10_negatives.tex",
                 "sec11_related.tex", "sec12_limits.tex", "sec13_conclusion.tex",
                 "fig_loop.tex"]:
        if name not in texts:
            fails.append("missing paper file %s" % name)
    stripped = strip_comments(body)
    for bad in BANNED:
        if bad in stripped:
            fails.append("banned string in the manuscript: %r" % bad)
    # cites and labels
    bib = set(re.findall(r"\\bibitem\{([^}]+)\}", texts.get("refs.tex", "")))
    cites = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", stripped):
        cites.update(k.strip() for k in m.split(","))
    for c in sorted(cites - bib):
        fails.append("cited but not in refs.tex: %s" % c)
    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped))
    refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", stripped))
    for r in sorted(refs - labels):
        fails.append("reference to undefined label: %s" % r)
    for m in re.findall(r"\\input\{([^}]+)\}", stripped):
        if not (PAPER / (m + ".tex")).exists():
            fails.append("input file missing: %s.tex" % m)
    for m in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", stripped):
        if not (PAPER / m).resolve().exists():
            fails.append("figure file missing: %s" % m)
    # numbers
    need = expected_numbers()
    missing = [(lab, s) for lab, s in need if s not in body]
    words = count_words(body)
    print("manuscript: %d files, %d words, %d citations, %d labels"
          % (len(files), words, len(cites), len(labels)))
    print("numbers gate: %d of %d quoted values found" % (len(need) - len(missing), len(need)))
    if missing:
        for lab, s in missing:
            print("  MISSING %-44s %r" % (lab, s))
        fails.append("%d quoted numbers not found in the manuscript" % len(missing))
    if fails:
        print("FAILED")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("gates pass")


if __name__ == "__main__":
    main()
