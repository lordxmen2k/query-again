"""Query a built loopread file from the shell.

    python3 -m loopread.query MODEL info
    python3 -m loopread.query MODEL next "the grand" [-k 5]
    python3 -m loopread.query MODEL ask dojir sarek sarek [--beam 2] [--rho 0.1] [--stop] [--top 5]
    python3 -m loopread.query MODEL complete "the war" [-n 40] [--seed 7] [--temperature 0.8] [--top-k 20]
    python3 -m loopread.query MODEL score "the cat sat on the mat"
    python3 -m loopread.query MODEL explain "the cat sat on the mat"
    python3 -m loopread.query MODEL --interactive           # one command per line on stdin
    python3 -m loopread.query MODEL --json next "the cat"   # JSON instead of prose

Every answer reports the page reads it cost.  In interactive mode --json prints one
JSON object per line; anything else prints the prose of the non-interactive mode.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shlex
import sys

from .infer import Inference


def build_parser():
    ap = argparse.ArgumentParser(prog="loopread.query",
                                 description="query a built loopread file")
    ap.add_argument("model", help="the .loop file")
    ap.add_argument("--json", action="store_true", help="print the answer as JSON")
    ap.add_argument("--cache", type=int, default=256, help="pages kept in the pager cache")
    ap.add_argument("--interactive", action="store_true",
                    help="read commands from stdin, one per line")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("info", help="what is in the file")

    p = sub.add_parser("next", help="the read-out for a context of up to two words")
    p.add_argument("context", nargs="+")
    p.add_argument("-k", type=int, default=5)

    p = sub.add_parser("ask", help="the loop: a start word and relation words")
    p.add_argument("start")
    p.add_argument("rels", nargs="+")
    p.add_argument("--beam", type=int, default=2)
    p.add_argument("--rho", type=float, default=0.0,
                   help="odds gate: keep two successors only if the runner-up is >= rho x top")
    p.add_argument("--stop", action="store_true",
                   help="stop early when the read-out's top word is a relation word")
    p.add_argument("--top", type=int, default=5)

    p = sub.add_parser("complete", help="sample words after a prompt")
    p.add_argument("prompt", nargs="*")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)

    p = sub.add_parser("score", help="nats and perplexity of a sentence")
    p.add_argument("sentence", nargs="+")

    p = sub.add_parser("explain", help="attribute a sentence's nats to the back-off order")
    p.add_argument("sentence", nargs="+")
    return ap


def run(inf, a):
    if a.cmd == "info":
        return inf.info()
    if a.cmd == "next":
        return inf.next_words(" ".join(a.context), k=a.k)
    if a.cmd == "ask":
        return inf.ask(a.start, a.rels, beam=a.beam, rho=a.rho, stop=a.stop, top=a.top)
    if a.cmd == "complete":
        return inf.complete(" ".join(a.prompt), n=a.n, seed=a.seed,
                            temperature=a.temperature, top_k=a.top_k)
    if a.cmd == "score":
        return inf.score(" ".join(a.sentence))
    if a.cmd == "explain":
        return inf.explain(" ".join(a.sentence))
    raise SystemExit("choose a command: info, next, ask, complete, score, explain")


def prose(cmd, r):
    if cmd == "info":
        return "\n".join("%-14s %s" % (k, v) for k, v in r.items())
    if cmd == "next":
        head = "context: %s" % (" ".join(r["context"]) or "(none)")
        if r["unknown"]:
            head += "   (unknown: %s)" % " ".join(r["unknown"])
        out = [head]
        for w, p in r["top"]:
            out.append("  %-14s %.4f" % (w, p))
        sp = r["special"]
        out.append("  special       <unk> %.4f  <eos> %.4f  <bos> %.4f"
                   % (sp["<unk>"], sp["<eos>"], sp["<bos>"]))
        out.append("reads: %d" % r["reads"])
        return "\n".join(out)
    if cmd == "ask":
        if r["abstained"]:
            return "abstain: %s   (reads %d)" % (r["reason"], r["reads"])
        out = ["start: %s   relations: %s" % (r["start"], " ".join(r["rels"]))]
        for t in r["trace"]:
            out.append("hop %d  %-10s -> %-58s (reads %d)"
                       % (t["hop"], t["rel"],
                          ", ".join("%s %.3f" % (w, p) for w, p in t["top"]), t["reads"]))
        out.append("answer: %s" % ", ".join("%s %.3f" % (w, p) for w, p in r["answer"]))
        out.append("hops: %d   support: %d   confidence: %.3f   reads: %d"
                   % (r["hops"], r["support"], r["confidence"], r["reads"]))
        return "\n".join(out)
    if cmd == "complete":
        return "%s\n(%d words, seed %d, %d reads)" % (r["text"], r["n"], r["seed"], r["reads"])
    if cmd == "score":
        return "tokens %d   nats %.3f   nats/token %.4f   ppl %.2f   reads %d" % (
            r["tokens"], r["nats"], r["nats_per_token"], r["ppl"], r["reads"])
    if cmd == "explain":
        out = ["tokens %d   nats/token %.4f   ppl %.2f   reads %d" % (
            r["tokens"], r["nats_per_token"], r["ppl"], r["reads"])]
        for k, v in r["by_order"].items():
            out.append("  %-16s n=%4d share=%5.1f%%  nats/token=%6.3f"
                       % (k, v["n"], 100 * v["share"], v["nats_per_token"]))
        return "\n".join(out)
    return json.dumps(r)


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    inf = Inference(a.model, cache=a.cache)
    if a.interactive:
        for line in sys.stdin:
            line = line.strip()
            if not line or line in ("quit", "exit"):
                break
            tokens = shlex.split(line)
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    sub = ap.parse_args([a.model, "--cache", str(a.cache)]
                                        + (["--json"] if a.json else []) + tokens)
            except SystemExit:
                print("bad command: %s" % line, flush=True)
                continue
            r = run(inf, sub)
            print(json.dumps(r) if a.json else prose(sub.cmd, r), flush=True)
        return
    if not a.cmd:
        ap.error("a command is needed (or --interactive)")
    r = run(inf, a)
    print(json.dumps(r) if a.json else prose(a.cmd, r))


if __name__ == "__main__":
    main()
