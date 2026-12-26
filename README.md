# Query Again

**Looping the read-out of a non-neural retrieval model.** A file-bound language model — a
dictionary, its associations, and a B+tree in one file — built in one streaming pass on two
CPU cores, whose read-out can be looped and queried at inference. The read-out is a
lookup; the loop asks the same dictionary again with the word the last read returned.

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 · Apache-2.0.
DOI: [10.5281/zenodo.25641757](https://doi.org/10.5281/zenodo.25641757)

One repository, five things: the **model** (`loopread/`), the **inference layer**
(`loopread.Inference` and `python3 -m loopread.query`), the **measurements** (`tools/`,
`eval/`), the **tests** (`tests/`), and the **design records** (`docs/`, `research/`). The
paper is built from `paper/` to `output/query-again.pdf`.

Three read-outs are measured through one interface (`docs/readouts.md`): the **count
table** (a dictionary, its associations and a B+tree in one file), a **learned
read-out** (a small decoder-only transformer whose float16 weights live in a paged
`.nn` file, trained with PyTorch and inferred in NumPy), and the learned read-out
with an **explicit kNN index** (`.knn`, an IVF datastore with its own pager). They are
tested on three testbeds: a **synthetic relational world** (ten seeds, two degrees,
three observation levels), **FB15k-237** (a real multi-hop knowledge graph), and
**WikiText-103** (one million tokens and a held-out block).

## Independence

This is a separate study, not a continuation. No code, data or text is imported from the
previous book; the previous work is cited as prior art and nothing else.

## What the model is

- **One file.** A page is 4 KiB; the file holds a word dictionary, an inverse table and an
  association table (context → successor counts) as three bulk-loaded B+trees, plus two
  dense arrays: the unigram counts and, for the discounted read-out, the continuation counts
  (N1+(. w): how many distinct words precede w). Every read goes through a pager that counts
  the page; the cache hits are counted separately.
- **The read-out** is the next-word distribution for a context of up to two words. The
  default is interpolated absolute discounting (Kneser-Ney):
  `p1(w) = N1+(. w) / N1+(. .)`,
  `p2(w | b) = max(c(b, w) − D2, 0) / c(b) + [D2 N1+(b, .) / c(b)] p1(w)`,
  `p3(w | a, b) = max(c(a, b, w) − D3, 0) / c(a, b) + [D3 N1+(a, b, .) / c(a, b)] p2(w | b)`.
  N1+(ctx, .) is the length of the stored successor list and c(ctx) the sum of its counts,
  so a discounted read costs no more pages than a mixture read. D3, D2 are fitted on a
  held-out fold (0.86, 0.77 on the 1M arm); without a fold the fixed 3/4 is used. The first
  build's interpolated mixture `L3 p3 + (1 − L3)[L2 p2 + (1 − L2) p1]` is kept as an
  ablation (`build(..., smoothing="interp")`).
- **The loop** takes a query — a start word and a list of relation words — and hops the
  read-out: at hop t the state is read with the context (state, r_t), the best `beam`
  successors of each state word are kept, and the state is the weighted mixture. Nothing is
  trained by the loop; the file is frozen.
- **The controller** replaces the fixed beam with a gate on the read-out's own odds: keep
  the runner-up only when its probability is at least `rho` times the top word's. A second
  rule stops the loop when the top word after a hop is one of the relation words (the
  read-out fell back to the prior, so the path is broken). Neither rule reads a page more.

## Install and the quickstart

```sh
pip install -e .                 # numpy + scipy; the CLI is loopread-query
pip install -e ".[dev]"         # + pytest, polars (the WikiText parquet stream)
pip install -e ".[train]"       # + torch, only to train a .nn model
python3 examples/quickstart.py   # a world from nothing, no download, no torch
```

The quickstart makes a 200-entity world at 80% of the facts, builds its `.loop` file,
asks a two-hop query with the loop and prints the answer, the page reads and the cache
hits. `.nn` models are trained by `tools/train_nn.py` and read by
`loopread.nn.NeuralModel`; inference never imports torch.

## Query it

```sh
python3 -m loopread.query data/world_obs100.loop info
python3 -m loopread.query data/world_obs100.loop ask dojir sarek sarek --beam 2 --top 3
python3 -m loopread.query data/world_obs80.loop  ask vibam sarek --beam 2 --top 3
python3 -m loopread.query data/world_obs80.loop  ask vibam sarek --beam 2 --rho 0.2 --stop
python3 -m loopread.query data/wt103_1m.loop   next the grand -k 5
python3 -m loopread.query data/wt103_1m.loop   complete the war -n 40 --seed 7 --top-k 20
python3 -m loopread.query data/wt103_1m.loop   score the cat sat on the mat
python3 -m loopread.query data/wt103_1m.loop   explain the cat sat on the mat
python3 -m loopread.query data/wt103_1m.loop   --interactive      # one command per line
python3 -m loopread.query data/wt103_1m.loop   --json next the cat
```

`ask` prints the read-out hop by hop and the answer; `next` prints the read-out's top
words and the mass on <unk>/<eos>/<bos>; `complete` samples; `score` gives nats and
perplexity of a sentence; `explain` says which order each token had to fall back on.
Every answer carries `reads` (pages fetched) and `hits` (pages served from the pager
cache). Unknown words are not guessed: `next` reports them and reads them as the unknown
token, `ask` abstains with answer None.

The same five questions are a Python API:

```python
from loopread import Inference
inf = Inference("data/world_obs100.loop")
inf.ask("dojir", ["sarek", "sarek"], top=5)
```

## What holds, measured

World: 200 entities, 4 relations, degree 2 (1,600 facts), queries of 1, 2 and 3 hops;
`eval/world.json`, seeds in the json. Language model: WikiText-103 raw-v1 training text
(Hugging Face mirror), tokenised here; arms of 1, 2 and 4 million tokens; test block = the
2,000 sentences after the 4M-token prefix (38,184 tokens), held out from every arm;
`eval/lm.json`. Both on two CPU cores. Page reads of a query are counted from the query's
words to the answer word: dictionary lookups of the start word and of each relation word,
the hops, the lookup of the answer word (gold checks are not counted).

**The loop composes.** With every fact stated and a beam of 2, recall of the gold answer set
is 1.00 at 1, 2 and 3 hops (beam 1 gives a single path: 0.50, 0.25, 0.13). Page reads per
query: 9, 22, 47 (the hops alone: 6, 18, 42). A one-hop read-out cannot answer a two-hop
query at any corpus size (recall 0.004 at 40% of the facts, 0.008 at 70%), because no single
sentence states the composition.

**What a hop is worth.** A table holding the compositions directly answers in one hop and
costs the storage: 9 reads (2-hop) and 14 (3-hop) at beams 4 and 8, against 34 and 83 for
the loop at beam 4, at **3.3× the keys (3.4× the bytes) for 2 hops and 12.5× the keys
(28.6× the bytes) for 3 hops** (385 KB and 3.2 MB against 112 KB).

**Observation is the failure mode.** With 80% of the facts stated, recall falls to 0.79, 0.63
and 0.53. A context that was never stated returns the prior: in 26 of 26 missing (x, r)
contexts the top-1 answer is the relation word itself (its continuation count is the
highest), not a nearby entity. The model cannot tell "no path stated" from "the path is the
prior"; abstention is a rule, not a property of the read-out.

**The controller buys reads at equal recall.** At 50% of the facts, 3 hops: fixed beam 2
spends 41.3 reads (recall 0.142); the odds gate at rho = 0.5 spends 32.4; the gate plus the
stop on the prior spends 27.3 at the same recall — **34% fewer reads**. At 80%: 45.8 → 38.3
→ 37.7. At 100% there is nothing to save: every read-out is a tie and the gate correctly
keeps both successors.

**Confidence is informative only when paths disagree.** On 2-hop queries with 50% of the
facts: confidence ≥ 0.6 → accuracy 1.00 (n=43); confidence ≈ 0.5 → accuracy 0.34 (n=90).

**The learned read-out on the worlds.** Sixty transformers (64 wide, 2 layers, 4 heads,
8-token window, the world's 207-word vocabulary, 112,704 parameters in 68 pages,
225,408 bytes of float16 weights), one per world and behind the same `Pager`: 66 pages
per forward call. At beam 2 with every fact stated and degree 2, recall is 1.000, 0.999
and 0.998 at 1, 2 and 3 hops (count table 1.000 at every hop) and the top word is in
gold for every query; at degree 3 it is 0.667, 0.450, 0.313 against 0.667, 0.448, 0.309.
Observation degrades it as it degrades the table: 0.794, 0.620, 0.519 at 80% of the
facts and 0.472, 0.249, 0.164 at 50%. The price runs the other way — 66.0, 198.0 and
460.6 page reads per query at 1, 2 and 3 hops against 9.0, 22.0 and 46.9 — because every
call reads the whole model: a cache holding the 68 pages makes it free, while the count
table keeps growing (23,656 keys, 3,280,896 bytes at depth 3). The gate buys less on
this arm: on held-out worlds it saves 18% of pooled reads at 80% of the facts
(paired difference -44.11, 95% CI [-54.96, -33.26], pooled recall 0.643 → 0.629) and
nothing at 50% (the interval covers zero), where the count table saved a third at
unchanged recall; the stop rule hardly fires, because the miss signature both rules
read is a property of a count table's back-off. Calibration: mean top-1 mass 0.300
against a hit rate of 1.000 at 100% of the facts (ECE 0.700), 0.649 against 0.664 at
50% (ECE 0.259) — confidence does not order accuracy. `eval/nn_world.json`,
`eval/nn_world_controller.json`.

**The language-model arm.** The discounted read-out lowers the 1M-token arm from the
mixture's 376.7 to **355.2** (interpolated bigram 409.2, unigram 812.0; 8.2% of test tokens
are out of vocabulary). More text lowers it further: **1M → 355.2 (30.9 MB, 4.21 reads per
token with a 256-page cache, 14.5 with none), 2M → 306.1 (56.0 MB, 6.11), 4M → 274.2
(100.8 MB, 8.44)**. Where the nats go on the 4M arm: 35.1% of tokens are trigram back-offs
at 8.45 nats (52.8% of all nats), 36.9% trigram hits at 3.38, 15.5% bigram hits at 4.25,
5.8% bigram back-offs at 9.74, 6.8% unknown at 2.73. Perplexity is limited by coverage, not
by smoothing.

**Looping text without an anchor is a cycle finder.** With the one-word context, iterating
the argmax read-out from all 19,997 vocabulary words is a finite map: 14 cycles, longest 4,
longest transient 10, and **99.8% of the vocabulary flows into one 4-cycle: the → first →
time → of → the** (`eval/lm_loop.json`). The world's loop composes because the relation
word re-anchors the read-out at every hop; free text has no such anchor.

**Samples** (4M arm, temperature 0.8, top-20, seed 7): prompts `the`, `in the`, `the war`:
readable phrases, then the read-out falls back into memorised runs and <unk>; the model
conditions on two words only, and on text it samples, it does not compose.


**On a real knowledge graph (FB15k-237).** 310,116 triples over 14,541 entities and 237
relations (mean out-degree 21.3, largest 1,518; in-degree up to 7,124). The world is the
union of the three splits; the corpus is a seeded fraction of the triples; queries are
random walks in the full graph (200 per depth, seed 7) and the gold answer is the full
reach set — multi-valued here (mean 7.645 at one hop, 127.68 at two). At beam 2 and every
triple stated: recall 0.634, 0.421 and 0.341 at 28.9, 77.0 and 147.7 reads (pooled 0.465
at 84.5; beam 4: 0.793, 0.562, 0.472). The support of a beam-2 state holds at most
`2^h` words, so the beam's own ceiling is 0.651, 0.556, 0.559: the loop reaches it at
one hop and falls short deeper, because a state word off the path need not have a
successor under the next relation at all and its read-out returns the prior, whose top
words on this graph are relation tokens. The odds gate therefore buys much less here:
at rho = 0.5 with the stop, 0.432 pooled recall at 71.6 reads against 0.465 at 84.5 for
the fixed beam (15.3% of the reads for 7.1% of the recall, relative). Materialising the
closure of the twelve most frequent two-hop chains would take 25,956 keys and 6,891,588
rows — 0.254 of the base keys and 22.2× its rows; one chain, (r126, r71), stores
1,632,667 pairs from 3,334 keys.

**The learned read-out on text.** The same interface with a decoder-only transformer
behind it (64 wide, 2 layers, 4 heads, 32-token window, 4,000-word vocabulary, 356,992
parameters, two epochs = 450 steps on the same million tokens, 867 s on two CPU cores;
inference in NumPy only, parity with PyTorch checked to 0.0044 in a logit). Block A
perplexity 189.73 against 355.22 for the count table on the same tokens — with a
*smaller* vocabulary (19.7% of block A unknown against 8.2%) and 31 words of context
against 2. The price is dense: a cold call reads the whole model, 184.0 pages per token
against 14.51 for the table; with a 256-page cache the model fits (195 pages, 798,720
bytes) and costs 0.00 reads per token against 4.21 for the table (0.59 at 4,096 pages).
Looped unanchored it is a cycle finder again: 2 cycles, both fixed points, 99.97% of
3,997 words flowing to "the". Calibration: top-1 accuracy 0.224 against a mean top-1
mass of 0.170 (ECE 0.053), all masses in the lowest bin.

**An explicit kNN index is pure cost at this scale.** A kNN-LM-style datastore of
60,000 (hidden state, next word) pairs from the same model (64 dims, 128 inverted
lists, 8.5 MB in 2,068 pages, k = 8) never helps on the dev slice: the best weight in
the grid is λ = 0 (model 246.48; λ = 0.1 gives 251.31, λ = 0.25 273.62, λ = 0.5 345.59),
and probing four lists instead of one gives 249.29 — still worse. On 300 held-out
sentences the model alone scores 169.60 and the index costs 16.1 page reads per token
(one list) or 67.0 (four). Reported as a negative with the scale stated.

## What was tried and did not work

- Fitting a single discount on the **dev fold** is optimistic: the fold shares articles with
  the table (dev 272 against test 339 on the first split), so the fold is used to compare
  variants, not to report.
- Per-context Ney discounts (D = n1/(n1+2n2) per context) were worse on dev (340 against
  278) than a global discount.
- A confidence gate on the **absolute** top-1 probability does not fire on a discounted
  read-out: a context with one successor still puts most mass on the back-off (top-1 ≈
  0.25, not 1). The odds ratio is the scale-free gate that works.
- More of the same triple corpus cannot compose (measured above); a bound triple count is
  no substitute for a longer sentence or a hop.
- The first build matched token strings after lowercasing and turned the corpus marker
  <unk> into the word "unk"; markers are now the unknown token, not a row in the
dictionary.
- A kNN-LM-style explicit index (60,000 keys, 128 lists) did not lower perplexity at
  this scale: the dev grid chose weight 0 on retrieval.
- The odds gate saves far less on a multi-valued gold: on FB15k-237 the runner-up is
  often a second correct answer, so pruning it costs recall (15.3% of reads for 7.1% of
  recall at rho = 0.5 with the stop).
- The gate's saving does not carry over to a learned read-out: on the worlds at 50% of
  the facts the count table's gate cuts a third of the page reads at unchanged recall,
  while the learned arm's gate saves nothing inside the same 98% recall criterion
  (\u03c1 = 0.01 would cut 21% of the reads for 3.4% of the recall), and the stop rule
  almost never fires on it.
- Raw Freebase names as corpus tokens: the tokeniser keeps runs of letters and digits
  and cuts `/m/0271t` into pieces, so the association table keys on fragments; the
  graph corpus uses `e<id>` and `r<id>` instead.

## Layout

```
loopread/    store.py  text.py  model.py  readout.py  world.py
             nn.py (NeuralModel, build_nn_file: the learned read-out, .nn files)
             knn.py (KnnIndex, build_knn_file: the IVF kNN datastore, .knn files)
             kg.py (FB15k-237 loader, corpus writer, random-walk queries, reach)
             infer.py (Inference: info, next_words, ask, complete, score, explain)
             query.py (python3 -m loopread.query)  ask.py  __main__.py
           __init__.py exports Inference, build, NeuralModel, build_nn_file
tests/       test_loopread.py — 27 tests in all: roundtrip, counts against brute
             force, both read-outs against their formulas, read counting, determinism,
             weight fit, the odds gate and the stop rule, generation, page chains,
             the blocklist, the inference API and the CLI; test_nn.py (the .nn file and
             the forward pass), test_kg.py (the graph, walks, reach), test_knn.py (the
             index, its pager, list lookup)
tools/       eval_world.py  eval_seeds.py  eval_calibration.py  eval_controller_top1.py
             eval_lm.py  eval_lm_cross.py  eval_lm_loop.py  check_overlap.py
             probe_smoothing.py  fetch_parquet.py  fetch_arxiv.py  fetch_fb15k.py
             train_nn.py  train_worlds.py  check_nn_parity.py  eval_nn_world.py
             eval_nn_lm.py  build_knn.py  eval_knn_lm.py  eval_kg.py
eval/        world.json  seeds.json  calibration.json  controller_top1.json
             lm.json  lm_cross.json  lm_loop.json  lm_overlap.json  smoothing.log
             fb15k_files.json  kg.json  nn_lm.json  knn_lm.json  nn_world.json
             nn_world_controller.json  nn_parity.json
             nn_world_parts/ (one part per world, so a sweep resumes)
docs/        readouts.md  superpowers/specs/2026-12-25-query-again-design.md
examples/    quickstart.py
research/    source_ledger.md  corrections.md  research_log.md  theory.md
```

## Run

```sh
python3 -m pytest tests/ -q
python3 tools/eval_world.py      # ~20 s
python3 tools/eval_lm.py         # ~8 min (needs data/parquet/train-00.parquet)
python3 tools/eval_lm_loop.py    # ~10 s
python3 tools/probe_smoothing.py # dev-fold comparison of smoothing variants

# the two newer arms
python3 tools/fetch_fb15k.py     # 6 files -> data/fb15k237/ (hashes in eval/fb15k_files.json)
python3 tools/eval_kg.py --nq 200            # ~10 min, eval/kg.json
python3 tools/train_worlds.py --threads 1    # 60 worlds, one process (needs torch)
python3 tools/eval_nn_world.py               # eval/nn_world.json from the parts
python3 tools/check_nn_parity.py             # torch vs numpy forward (needs torch)
/workspace/.venv/bin/python tools/train_nn.py --data data/wt103_1m.txt \
    --out data/wt103_1m_nn --vocab 4000 --d-model 64 --n-layer 2 --n-head 4 \
    --ctx 32 --batch 256 --epochs 2 --lr 3e-3 --seed 0 --dev-sents 200
python3 tools/eval_nn_lm.py                  # eval/nn_lm.json
python3 tools/build_knn.py --model data/wt103_1m_nn.nn --corpus data/wt103_1m.txt \
    --out data/wt103_1m_knn.knn --keys 60000 --nlist 128 --iters 8 --seed 0
python3 tools/eval_knn_lm.py                 # eval/knn_lm.json
```

The corpus is downloaded once to `data/parquet/` (gitignored):
`https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet`
(156,987,808 bytes; read with polars).
