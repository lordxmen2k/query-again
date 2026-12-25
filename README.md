# Query Again

**Looping the read-out of a non-neural retrieval model.** A file-bound language model — a
dictionary, its associations, and a B-tree in one file — built in one streaming pass on two
CPU cores. The read-out is a lookup; the loop asks the same dictionary again with the word the
last read returned.

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 · Apache-2.0.

One repository, four things: the **model** (`loopread/`), the **measurements** (`tools/`,
`eval/`), the **tests** (`tests/`), and the **paper** (`paper/`, built to
`output/query-again.pdf`). The design is `docs/superpowers/specs/2026-12-25-query-again-design.md`.

## Independence

This is a separate study, not a continuation. No code, data or text is imported from the
previous book; the previous work is cited as prior art and nothing else.

## What the model is

- **One file.** A page is 4 KiB; the file holds a word dictionary, an inverse table and an
  association table (context → successor counts) as three bulk-loaded B+trees, plus a dense
  unigram array. Every read goes through a pager that counts the page (1 page = 1 read).
- **The read-out** is the next-word distribution for a context of up to two words:
  `p(w | a, b) = L3 p3 + (1 - L3)[L2 p2 + (1 - L2) p1]`, where p3 and p2 are the normalised
  successor counts and p1 is the unigram frequency; a context that has no key hands its mass
  to the lower order.
- **The loop** takes a query — a start word and a list of relation words — and hops the
  read-out: at hop t the state is read with the context (state, r_t), the best `beam`
  successors of each state word are kept, and the state is the weighted mixture. Nothing is
  trained by the loop; the file is frozen.

## What holds, measured

World: 200 entities, 4 relations, degree 2 (1,600 facts), queries of 1, 2 and 3 hops;
`eval/world.json`, seeds in the json. Language model: WikiText-103, first 1M words, 20k vocab;
`eval/lm.json`. Both on two CPU cores.

**The loop composes.** With every fact stated and a beam of 2, recall of the gold answer set
is 1.00 at 1, 2 and 3 hops (beam 1 gives a single path: 0.50, 0.25, 0.13). Page reads per
query: 10, 26, 58. A one-hop read-out cannot answer a two-hop query at any corpus size
(recall 0.004 at 40% of the facts, 0.008 at 70%), because no single sentence states the
composition.

**What a hop is worth.** A table holding the compositions directly answers in one read, and
costs the storage: one read of a composed table costs 14 (2-hop) and 39 (3-hop) page reads
against 38 and 94 for the loop, at **3.3× the keys (3.4× the bytes) for 2 hops and 12.5× the
keys (29.6× the bytes) for 3 hops** (380 KB and 3.2 MB against 106 KB).

**Observation is the failure mode.** With 80% of the facts stated, recall falls to 0.79, 0.63
and 0.53. A context that was never stated returns the model's most frequent token
(a relation word in 26 of 26 cases), not a nearby entity.

**Confidence is informative only when paths disagree.** On 2-hop queries with 50% of the
facts: top-1 confidence 0.93 → accuracy 1.00 (n=43); confidence 0.50 → accuracy 0.42
(n=101).

**The language-model check.** Build 7 s, 25.7 MB, 20k vocab, 767,890 scored tokens in the
built tables. Test: perplexity 376.6 (interpolated bigram 405.8, unigram 817.5); 3.8 page
reads per token with a 256-page cache, 13.5 with no cache; samples are below.

## Layout

```
loopread/    store.py (pages, counting pager, B+tree)  text.py  model.py  readout.py  world.py
tests/       test_loopread.py — 9 tests: roundtrip, counts against brute force, mixture
             identity, read counting, determinism, weight fit, generation, page chains
tools/       eval_world.py  eval_lm.py  (make_figures.py, build scripts to come)
eval/        world.json  lm.json and the logs of the runs
paper/       main.tex, sections, refs — the manuscript
research/    source_ledger.md  research_log.md  corrections.md
docs/        superpowers/specs/2026-12-25-query-again-design.md
```

## Run

```sh
python3 -m pytest tests/ -q
python3 tools/eval_world.py      # ~5 s
python3 tools/eval_lm.py         # ~2.5 min (needs data/wt103_1m.txt, the public corpus)
```
