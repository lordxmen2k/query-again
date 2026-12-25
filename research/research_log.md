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
