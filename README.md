# Query Again

**Looping the read-out of a non-neural retrieval model.** A file-bound language model — a
dictionary, its associations, and a B+tree in one file — built in one streaming pass on two
CPU cores, whose read-out can be looped and queried at inference. The read-out is a
lookup; the loop asks the same dictionary again with the word the last read returned.

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 · Apache-2.0.

One repository, five things: the **model** (`loopread/`), the **inference layer**
(`loopread.Inference` and `python3 -m loopread.query`), the **measurements** (`tools/`,
`eval/`), the **tests** (`tests/`), and the **design records** (`docs/`, `research/`). The
paper will be built from `paper/` to `output/query-again.pdf`.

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

## Layout

```
loopread/    store.py  text.py  model.py  readout.py  world.py
             infer.py (Inference: info, next_words, ask, complete, score, explain)
             query.py (python3 -m loopread.query)  ask.py  __main__.py
tests/       test_loopread.py — 19 tests: roundtrip, counts against brute force, both
             read-outs against their formulas, read counting, determinism, weight fit,
             the odds gate and the stop rule, generation, page chains, the blocklist,
             the inference API and the CLI
tools/       eval_world.py  eval_lm.py  eval_lm_loop.py  probe_smoothing.py
eval/        world.json  lm.json  lm_loop.json
docs/        superpowers/specs/2026-12-25-query-again-design.md
research/    source_ledger.md  research_log.md  theory.md
```

## Run

```sh
python3 -m pytest tests/ -q
python3 tools/eval_world.py      # ~20 s
python3 tools/eval_lm.py         # ~8 min (needs data/parquet/train-00.parquet)
python3 tools/eval_lm_loop.py    # ~10 s
python3 tools/probe_smoothing.py # dev-fold comparison of smoothing variants
```

The corpus is downloaded once to `data/parquet/` (gitignored):
`https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet`
(156,987,808 bytes; read with polars).
