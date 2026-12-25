# What a lookup read-out can compose, and what a hop costs

A short theory note for the query-again study. It states the five things the experiments show,
with the measurement that anchors each one. Numbers come from `eval/world.json`, `eval/lm.json`
and `eval/lm_loop.json`; seeds are in those files.

## Setting

A world W is a set of entities E, a set of relations R and a function edges(x, r) -> tuple of
successors. A corpus C states a sample of the facts as sentences of three words, "x r y" (x, y
the entity words, r a relation word). The model is one file: the successor counts of contexts of
up to two words, in a B+tree, and the read-out p(w | a, b) reads those counts at the trigram
order and falls back to the bigram and unigram orders. A query is q = (x0, r1 .. rh); its gold
set is Reach_W(x0, r1 .. rh) computed from W, not from C. The loop reads the file with the
context (state, r_t) at hop t.

## 1. One read answers one step

Every successor list the file holds comes from a sentence of C: its entries are the words that
were written immediately after the context's two words in some sentence. So the trigram table
is a table of *statements*, not of closures: when C states only facts "x r y", the successors
of (x, r) are exactly the stated y of that pair (one step), and no key (x, r) holds a two-step
answer unless the corpus happens to state it as a fact.

This is about mass, not about exact zero: the back-off puts positive probability on every word
of the vocabulary, so a one-read query on an h-hop question returns *something* — just not the
closure. Measured on two-hop queries at 40% and 70% of the facts, the best one-read recall is
0.004 and 0.008, against 0.149 and 0.455 for the loop (`more_corpus` in world.json).

## 2. Depth is the length of the composition the corpus does not state

With every fact stated and beam >= degree, the loop's state after t hops is exactly
Reach_W(x0, r1 .. rt) (measured recall 1.00 at 1, 2 and 3 hops, degree 2, beam 2; a beam of 1
keeps one path and gives 0.50, 0.25, 0.13). Induction on t: hop t reads the context (y, r_t)
for every y in the state; each key exists in C, its stored successors are exactly edges(y, r_t),
the discounting keeps them above the back-off mass, and the beam is at least their number — so
every successor is kept and nothing else is.

Consequently the depth a read-out needs is the length of the composition chain that the corpus
never states, and it is not a function of corpus size: a corpus of triples states no chain of
length two. Section 4 is that statement in its negative form.

## 3. The price of a hop is the closure

The materialised alternative states the compositions. For each entity x and each relation
sequence s of length h it writes one sentence "x σ z" for every z in Reach_W(x, σ), where σ is
a new word for the sequence. The table then has one trigram key per (x, σ): at most |E|·|R|^h
keys, plus |R|^h new words in the dictionary. One read of that key answers the query at depth h.

Measured (200 entities, 4 relations, degree 2):

| depth | keys | bytes | one read of the composed table | the loop |
|---|---|---|---|---|
| 1 | 1,897 | 114,688 B | 9 reads, beam 2 | 9 reads, beam 2 |
| 2 | 6,259 (x3.3) | 385,024 B (x3.4) | 9 reads, beam 4 | 34 reads, beam 4 |
| 3 | 23,656 (x12.5) | 3,280,896 B (x28.6) | 14 reads, beam 8 | 83 reads, beam 4 |

The loop's storage is the same at every depth and its reads grow with the reachable set at each
hop (the final hop alone costs deck(h) times the reads of a hop on one state word). The
materialised table's storage grows exponentially in depth and its reads do not. The exchange
rate a hop buys is therefore: one hop replaces a table whose keys multiply by |R|^h and whose
bytes at depth 3 are 28.6 times the base table, and it spends a number of page reads that is
linear in the reachable set at each hop. One read of a composed table is a read that must
return up to degree^h words, which is why its fastest beam is wider than the loop's.

## 4. More corpus of the same form cannot compose

Adding facts to C adds keys of the same three forms — trigram keys (x, r) and (r, y) and the
end-of-sentence ones — and bigram keys. The answer of a two-hop query is a word z that is
never written after the context (x, r) by any fact sentence; so no amount of facts of the
stated form creates the key (x, r) -> z. Measured: at 40% and 70% of the facts the one-read
recall on two-hop queries stays at 0.004 and 0.008 while the loop's rises with the sample
(0.149, 0.455).

The contrast with the language-model arm is the point. On text more corpus does help the
read-out — the test perplexity falls from 355.2 to 306.1 to 274.2 as the training text grows
from 1 to 2 to 4 million tokens (same test block, same vocab) — because there the read-out is
estimating a distribution from the text and more text is more evidence. A lookup read-out on a
relational world is limited by *which sentences exist*, not only by how many.

## 5. The loop needs an anchor: text without one is a cycle finder

On the world the loop is a family of maps indexed by the relation word: f_r(w) = read-out(w, r).
The query supplies the index r at every hop, which is why hop t can mean a different relation
from hop t-1. Free text supplies no relation word. With the one-word context the loop is the
single map f(w) = argmax_y p(y | w) on a finite vocabulary, and every orbit of a finite map ends
in a cycle (pigeonhole). Measured on the 1M-token language-model arm, from all 19,997
vocabulary words: 14 cycles, longest 4, longest transient 10, mean transient 2.37, and 99.8% of
the vocabulary flows into one 4-cycle — the -> first -> time -> of -> the. In 30.4% of the words
the unmasked argmax is a special token, which the read-out masks.

So looping the read-out on text does not deepen it: with no anchor the read-out is a map whose
orbits close. The loop is a query mechanism, and its depth is the number of relations asked of
it — not a property of the model.

## 6. What the depth cannot do: the miss is indistinguishable from the prior

If a fact was not stated, the key (x, r) is absent and the read-out returns the lower order's
distribution — p(. | r) from the bigram table, spread by the continuation unigram. In this
world the relation word has the highest continuation count (it follows every entity), so the
top-1 answer for a missing (x, r) is the relation word itself: 26 of 26 missing contexts at 80%
of the facts. The model cannot tell "no path was stated" from "the path is the prior".
Abstention is therefore a rule of the query layer, not a property of the read-out: the
controller's stop rule fires on it (a hop whose top word is a relation word ends the loop) and
saves 34% of the reads on 3-hop queries at 50% of the facts at unchanged recall.

## 7. What the controller changes, and why the gate is on the odds

A beam is a bet on the read-out's second choice. The gate keeps the runner-up only when its
probability is at least `rho` times the top word's. The criterion is a ratio because the
absolute top-1 probability of a discounted read-out is not a confidence: a context with one
successor still puts about 0.75 of its mass on the back-off (top-1 ≈ 0.25 in this world), so an
absolute threshold of 0.5 never fires. Measured at 50% of the facts, 3 hops: fixed beam 2 costs
41.3 reads at recall 0.142; the gate at rho = 0.5 costs 32.4; the gate plus the stop on the
prior costs 27.3 at the same recall. At 100% of the facts there is nothing to save, because
every read-out is a tie and the gate keeps both successors.

## What is not claimed

Nothing here is a law about learning or about nats. Propositions 1, 2 and 4 are statements
about what a table of statements can hold; the numbers are measurements of one table, one
world and one corpus. The language-model arm is a single-slice measurement with a vocabulary of
20,000 words; its out-of-vocabulary rate is 8.2% at 1M tokens and the loss is dominated by
unseen trigram continuations (35% of tokens at 8.4 nats).
