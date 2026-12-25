#!/bin/sh
# Build the paper: figures -> three XeLaTeX passes -> verify -> output/query-again.pdf
#
#   sh build.sh          (figures first need the eval/ files; see README)
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

echo "== 1. figures"
python3 build/make_figures.py

echo "== 2. gates on the manuscript"
python3 build/check_manuscript.py

echo "== 3. the paper, three passes"
cd paper
xelatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1 || {
  tail -30 _main.stdout; exit 1; }
xelatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1 || {
  tail -30 _main.stdout; exit 1; }
xelatex -interaction=nonstopmode -halt-on-error main.tex > _main.stdout 2>&1 || {
  tail -30 _main.stdout; exit 1; }
cd "$ROOT"

mkdir -p output
cp paper/main.pdf output/query-again.pdf

echo "== 4. verify the finished PDF"
python3 build/verify.py
