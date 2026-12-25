# Research log

## 2026-12-25 — opening the study

- The previous deep-research report ended with one setting that "collides with none of the
  papers above": looping the read-out of a non-neural retrieval model. The owner asked for a
  separate repository and a separate model to test it, independent of the previous book.
- Repository created: query-again. Package loopread. Nothing imported from the previous book.
- Model chosen: a file-bound n-gram language model (dictionary, association table, B-tree),
  whose read-out is the next-word distribution obtained from context keys. The loop applies
  the read-out to (state word, relation word) and hops.
- First design decisions:
  - the loop is studied on a synthetic relational world in which the gold answer is computed
    from the world, while the model is built from a sample of its facts (obs);
  - the rival to the loop is the materialised composed table, because more of the same corpus
    cannot state a composition;
  - the LM arm is a public text (WikiText-103 slice) so that "the model" is a language model.
- Two bugs found and fixed by the tests and the runs:
  - the B+tree internal nodes were first built with separators for children 1..n and a child0
    outside the entries, which made the first child unreachable; rebuilt as max-key
    separators for every child.
  - the mixture weight fit first flagged a trigram as present when the whole trigram existed
    rather than the context, which made the fit prefer L3 = 0.95 and the test perplexity
    collapse; corrected to context existence.
  - the composed corpus was written in relation order, so a tail dev fold held out one whole
    composite relation; the composed corpora are now shuffled.
  - a random dev fold put the tail test sentences inside the training text (perplexity 20);
    the LM arm now trains on the first 90% of sentences and tests on the next 2,000.

- The world generator spelled an entity name that the owner asked to replace (it is in the
  blocklist now); the entity list was regenerated: same aggregate results, new names.

## 2026-12-25 — second pass: the read-out, the controller, the corpus, the inference layer

- **The read-out is discounted now.** The first build used the linear mixture
  p = L3 p3 + (1 - L3)[L2 p2 + (1 - L2) p1] (376.6 on the first split). The default is
  interpolated absolute discounting (Kneser-Ney): the continuation unigram
  p1(w) = N1+(. w)/N1+(. .) in a second dense array, and one discount per order on the
  stored counts. Discounts are fitted on the dev fold; with no dev fold the fixed 3/4 is
  used. The mixture is kept as an ablation (smoothing="interp").
- **Dev-fold comparison** (tools/probe_smoothing.py, 1M arm, dev ppl): single global
  discount 0.86 -> 272.2; modified KN with three discounts per order -> 270.0; per-context
  Ney discount -> 339.9; raw unigram as the back-off -> 290.0; unigram cont 1222.4 against
  unigram raw 1001.5. Kept the single global discount per order: modified KN buys 0.8% on
  dev for six parameters, and per-context Ney is worse.
- **The dev fold is optimistic**: it shares articles with the table (dev 272 against test
  339 on the first split). The fold is used to compare variants; numbers are reported on
  the held-out test block only.
- **A degenerate-discount bug**: the Ney histogram estimate D = n1/(n1+2n2) returns about
  1 when every fact is stated once (a table of facts, not of text). With that discount the
  composed-table recall collapsed from 1.00 to 0.19 at depth 3. The estimate is now only
  recorded in the header (disc_hist); without a dev fold the fixed 3/4 is used.
- **The corpus marker <unk> was becoming the word "unk"** (the tokeniser stripped the
  brackets). It is now the unknown token; the dictionary no longer holds a word "unk"
  (0.64% of test tokens were markers).
- **Reads per query are now the whole path**: from the query's words (dictionary lookup of
  the start word and of each relation word) through the hops to the answer word (inverse
  lookup). The gold check is evaluation, not query, and is not counted. The hop reads are
  reported separately. Old numbers (10/26/58) counted the gold lookups and skipped the
  query's own word lookups; the new ones are 9/22/47 at beam 2 (hops alone 6/18/42).
- **The controller** (loopread/readout.py): an odds gate — keep the runner-up only when its
  probability is at least rho times the top word's — and a stop rule — a hop whose top
  word is a relation word ends the loop (the prior came back). An absolute-confidence gate
  (tried first) does not fire on a discounted read-out: a context with one successor puts
  about 0.75 of its mass on the back-off (top-1 about 0.25), so the ratio is the scale-free
  criterion. rho = 0 is beam 2, rho > 1 is beam 1.
  Measured (180 queries, 1-3 hops): at obs 0.5, h=3: beam 2 41.3 reads at recall 0.142;
  gate rho=0.5 32.4; gate + stop 27.3 at the same recall. At obs 0.8: 45.8 -> 38.3 -> 37.7.
  At obs 1.0 nothing is saved: every read-out is a tie and the gate keeps both.
- **The language-model arm moved to one raw-text source**: WikiText-103 raw-v1 training
  shard 00 (Hugging Face mirror, 156,987,808 bytes, read with polars because pyarrow is not
  installed; the download needed range requests because the first stream was cut at 140.9 MB).
  The tokenised stream is cut into sentences; arms of 1M, 2M, 4M tokens; the test block is
  the 2,000 sentences after the 4M prefix (38,184 tokens), held out from every arm.
  Result: 1M 355.2 (30.9 MB, 4.21 reads/token cached, 14.5 cold), 2M 306.1 (56.0 MB, 6.11),
  4M 274.2 (100.8 MB, 8.44). The 1M ablation: discounted 355.2, mixture 376.7, interpolated
  bigram 409.2, unigram 812.0; OOV rate 8.2%.
- **Where the nats go** (4M arm, explain_sentences): trigram back-off 35.1% of tokens at
  8.45 nats (52.8% of all nats), trigram hit 36.9% at 3.38, bigram hit 15.5% at 4.25, bigram
  back-off 5.8% at 9.74, unknown 6.8% at 2.73. Coverage, not smoothing, is the limit.
- **The unanchored loop on text is a cycle finder** (tools/eval_lm_loop.py): the map
  f(w) = argmax_y p(y | w) over 19,997 words has 14 cycles, longest 4, longest transient 10,
  mean 2.37, and 99.8% of the vocabulary flows into one 4-cycle: the -> first -> time -> of.
  In 30.4% of words the unmasked argmax is a special token (masked by the read-out). The
  world loop composes because its relation word re-anchors the read-out at every hop;
  text supplies no anchor. Written up in research/theory.md with the rest of the small theory.
- **The inference layer**: loopread.Inference (info, next_words, ask, complete, score,
  explain; reads and cache hits on every answer; unknown words are reported and mapped to
  the unknown token in next_words/complete, abstained on in ask) and a CLI
  python3 -m loopread.query MODEL ... with the same six commands, --json, --interactive
  (one command per line) and prose output. loopread/__main__.py makes it
  python3 -m loopread MODEL .... 19 tests now, including the CLI through a subprocess.
- Bugs caught while building it: build() reported len(bi)/len(tri) after deleting them for
  memory (removed by capturing the types first); Inference.complete passed the prompt's
  strings to word(); the interactive parser rejected an unquoted multi-word context (the
  CLI now takes nargs and joins).

