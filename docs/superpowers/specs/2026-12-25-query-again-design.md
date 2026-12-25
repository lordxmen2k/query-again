# Query Again — design

**Status:** draft, 2026-12-25. Author: Gerald Enrique Nelson Mc Kenzie (Tico Internet LLC).
**Licence:** Apache-2.0. **Repo:** query-again. **Package:** loopread.

## 1. The question

A file-bound language model is a dictionary, its associations and a B-tree in one file; it
is built in one pass, and every read is a page read that can be counted. Its *read-out* is a
lookup: given a context, it returns a distribution over the next word. This paper asks what
happens when that read-out is **looped** — when the word one read returns becomes the context
of the next read — and what the loop costs and buys compared with storage.

The loop is not a looped transformer. There is no trainable block, no gradient, no hidden
state: the map being iterated is a lookup in a dictionary. That is the point. The two
quantities the looped-model literature argues about — compute spent iterating versus storage
spent on parameters — are here countable to the byte (keys, bytes) and to the page (page
reads). The paper's claim is a measurement, not a law.

## 2. What is looped

- The model is built from a corpus in one streaming pass: a word dictionary (word -> id), and
  an association table (context -> successor counts), each in a bulk-loaded B-tree, all in one
  file read page by page.
- The **read-out** is the next-word distribution given a context of up to two words:
  p(w | a, b) = l2 * p3(w | a, b) + l1 * p2(w | b) + l0 * p1(w),
  where p3, p2, p1 are the normalised successor counts of the trigram, bigram and unigram
  keys, and l2, l1, l0 are three weights fitted on a held-out fold.
- The **loop** applies the read-out with an adapter: a query is a start word x0 and a list of
  relation words r1..rh. At hop t the state is x_{t-1}; the read-out is asked for p(. | x_{t-1}, r_t);
  the distribution over x_t is the state for the next hop. With a beam of width B the state is
  a set of words with weights, and the answer is the union (or a ranked list) of the endpoints
  after h hops. In words: *query the dictionary for the successor of (x, r), then query it
  again with the answer and the next r.*

## 3. The dials, mapped from the sliding scale

| dial (looped transformers) | this model |
|---|---|
| number of passes r | number of hops h in the query |
| per-token exit | when the loop stops: fixed h, or a confidence threshold, or a hit check |
| sharing | the same file is read at every hop (fully tied) |
| placement | the loop sits in the read-out: between the read and the next key |
| carried state | the current word (and, with a beam, a weighted set of words) |
| gradient horizon | none: the file is frozen; nothing is trained by the loop |

Two dials the literature has opened are tested here as controls: the **mixing read-out**
(beam width B: how much of the read-out's distribution is carried forward) and **stopping**
(a confidence threshold versus a fixed hop count).

## 4. The questions, and what would count as an answer

Q1 *Does the loop compose?* On a relational world (entities, relations, facts stated as
three-word sentences), a query (x0, r1..rh) has a gold answer set = the set reachable after h
hops in the *full* world; the model is built from a *sample* of the world's facts (the corpus).
Measure: recall of the gold set after h hops, and the probability mass placed on gold, as h
grows; the same for a one-hop read-out with more corpus.

Q2 *What is a hop worth?* Build the materialised alternative: a table that states the h-hop
compositions directly (extra relation words, more facts). Count the keys and bytes it needs
and the page reads it costs; compare with h hops on the base table (keys, bytes, page reads).
The exchange rate is the measurement: one hop is worth so many keys and so many bytes.

Q3 *Do the dials behave?* Beam width B: recall versus page reads. Stopping: a confidence
threshold on the read-out versus a fixed hop count on queries whose true depth varies; is the
confidence calibrated (does high confidence mean correct)? Carried state: a visited set on
cyclic queries.

Q4 *What fails?* Sampling misses (unseen (x, r) keys -> back-off to the relation prior);
error compounding across hops; hub entities that win the distribution by degree; calibration
of the read-out's confidence; and any case where a hop does not beat more corpus.

Q5 *The language-model check.* On a public word-level corpus the same file model is scored
(perplexity, page reads per word) and sampled from (generation), so that "the model" is a
language model and not only a table: build -> score -> generate -> query.

The paper reports each measurement with seeds, counts and the exact commands that produced
them, and reports the negatives.

## 5. Design rules (invariants the tests enforce)

1. One file. After build the model reads only that file; every read goes through a counting
   pager; the count is reported for every lookup, score and query.
2. Determinism. A seed fixes the vocab, the world, the sample, the beam and the generator;
   the same seed gives a byte-identical file and identical metrics.
3. The reference is brute force. Every lookup is checked against an in-memory dictionary of
   the same counts; every loop answer against an explicit path enumeration.
4. Abstention is an answer. An unknown key returns None, not a plausible word; the read-out
   back-off is a separate, counted choice.
5. The gold is computed from the world, not from the model's table; a question whose gold
   cannot be reached from the sampled corpus is reported, not hidden.
6. No code, data or text from the previous book's repository is imported; the previous work
   is cited, not continued.

## 6. First implementation plan

1. loopread/store.py — pages, counting pager, bulk-loaded B+tree (leaf inline values up to
   INLINE bytes; longer values in page chains).
2. loopread/text.py — tokenise, vocabulary, sentence split.
3. loopread/model.py — build from corpus, load, word lookups, successor lookups, mixed
   next-word distribution, weights fitted on a dev fold, score, generate.
4. loopread/world.py — the relational world, its corpus, its queries, gold sets.
5. loopread/readout.py — the loop: fixed hops, beam, stopping, mass-based read-out.
6. tests/test_loopread.py — invariants 1-5 on a hand corpus and a small world.
7. tools/ — eval_lm.py, eval_world.py, eval_loop.py, make_figures.py.
8. paper/ — built with pdflatex to output/query-again.pdf.
