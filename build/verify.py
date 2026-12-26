#!/usr/bin/env python3
"""Verify the finished PDF, not the build log: fonts, glyphs, warnings, text.

    python3 build/verify.py

Exit status is nonzero if any gate fails.  The gates are the ones of the book
method: zero LaTeX warnings (any Warning line, not only LaTeX Warning), zero missing
characters, zero undefined references, no overfull box above 25 pt, every font
embedded, no control sequence or placeholder in the extracted text, and the
trimmed PDF in output/.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG = ROOT / "paper" / "main.log"
PDF = ROOT / "output" / "query-again.pdf"
SRC = ROOT / "paper" / "main.pdf"
BAD_TEXT = ["\\idx{", "\\begin{", "\\end{", "\\item", "PLACEHOLDER", "TODO",
            "lorem ipsum", "Mavis", "MiniMax", "ChatGPT", "undefined", "??"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def main():
    fails = []
    if not SRC.exists():
        raise SystemExit("no paper/main.pdf: run sh build.sh first")
    log = LOG.read_text(errors="replace")
    warnings = [l for l in log.splitlines() if "Warning" in l]
    missing = len(re.findall(r"Missing character", log))
    undef = [l for l in log.splitlines() if "undefined" in l.lower()
             and "reference" in l.lower()]
    err = [l for l in log.splitlines() if l.startswith("!")]
    over = []
    for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log):
        if float(m.group(1)) > 25.0:
            over.append(float(m.group(1)))
    pages = run(["pdfinfo", str(SRC)]).split("Pages:")[1].split("\n")[0].strip()
    fonts = run(["pdffonts", str(SRC)])
    not_emb = [l for l in fonts.splitlines()[2:] if l.strip() and " no " in l]
    text = run(["pdftotext", "-layout", str(SRC), "-"])
    found = [t for t in BAD_TEXT if t in text]
    size = run(["pdfinfo", str(SRC)])
    m = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+)", size)
    dims = (float(m.group(1)), float(m.group(2))) if m else (0, 0)

    print("pages %s | page size %.0f x %.0f pt | fonts %d | warnings %d | missing chars %d | overfull>25pt %d"
          % (pages, dims[0], dims[1], len(fonts.splitlines()) - 2, len(warnings), missing, len(over)))
    if err:
        fails.append("LaTeX errors: %s" % err[:3])
    if warnings:
        fails.append("%d warning lines: %s" % (len(warnings), warnings[:5]))
    if missing:
        fails.append("%d missing characters" % missing)
    if undef:
        fails.append("undefined references: %s" % undef[:3])
    if over:
        fails.append("overfull hboxes above 25 pt: %s" % over[:5])
    if not_emb:
        fails.append("fonts not embedded: %s" % not_emb[:3])
    if found:
        fails.append("bad text in the PDF: %s" % found)
    if abs(dims[0] - 612) > 1 or abs(dims[1] - 792) > 1:
        fails.append("page size is not letter: %s" % (dims,))
    if not PDF.exists() or PDF.stat().st_size < 50000:
        fails.append("output/query-again.pdf missing or too small")
    for f in ("fig_composition.pdf", "fig_price.pdf", "fig_controller.pdf",
              "fig_calibration.pdf", "fig_lm.pdf", "fig_nn.pdf"):
        if not (ROOT / "figures" / f).exists():
            fails.append("figure missing: %s" % f)
    if fails:
        print("FAILED")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("verified: 0 errors, 0 warnings, all fonts embedded, %s pages" % pages)
    with open(ROOT / "output" / "verify.txt", "w") as f:
        f.write("pages %s\ndims %.0f x %.0f\nfonts %d\n" % (pages, dims[0], dims[1],
                                                           len(fonts.splitlines()) - 2))


if __name__ == "__main__":
    main()
