# Zenodo metadata

**Title**
Query Again: What a Looped Read-Out Composes, and What a Hop Costs

**Author**
Gerald Enrique Nelson Mc Kenzie

**Affiliation / imprint**
Tico Internet LLC

**Publication date**
2026-12-25

**Resource type**
Publication → Book (paper-length monograph); the repository also holds software (the \`loopread\` package), tests and the measurement logs

**DOI**
10.5281/zenodo.25641757

**Licence**
Apache License 2.0

**Language**
English (British spelling)

**Keywords (generic, 10)**
language models; transformers; machine learning; artificial intelligence; information retrieval;
knowledge graphs; multi-hop reasoning; evaluation and benchmarking; reproducibility;
storage systems and paging

**Keywords (specific, 10)**
looped read-out; file-bound language model; page reads; paged float16 weights (.nn, LOOPNN01);
composed tables (closure materialisation); odds gate; relational world benchmark; FB15k-237;
WikiText-103; kNN-LM datastore

**Description**

A file-bound language model answers by reading pages. Ask it again — append the relation word
to the context, and the word its last read returned — and the lookup **composes**: on a
relational world of 200 entities and four relations, with every fact stated and a beam at
least as wide as the branching, the state after t hops is exactly the set reachable in t
relation steps (recall 1.000 at one, two and three hops), at 9.0, 22.0 and 46.9 page reads
per query. **Composition is a property of the loop, not of the read-out.** The same
instrument — the same loop, gate, gold sets and page counter — is then run on a learned
read-out (a 64-wide transformer whose float16 weights are read as pages) on the same sixty
worlds and on WikiText-103, on FB15k-237 read as the same table, and on a kNN datastore over
the learned model's hidden states. The results are mixed and reported as such: the learned
read-out composes at the same recall and costs 66.0, 198.0 and 460.6 page reads per query
cold, and halves the perplexity of the count table on the same million tokens (189.73 against
355.22); the odds gate that saves a third of the reads on the count table saves nothing on
the learned arm at half the facts; the kNN index costs 16.1 page reads per token for no
perplexity gain at the scale built; and the table of composed two-hop chains on FB15k-237 is
22.2 times the rows of the graph itself. The currency throughout is the storage axis — keys,
bytes, pages read — measured through one counting pager. 557 quoted values are gated against
the evaluation logs, 27 tests pass, and the code is Apache 2.0 at
https://github.com/lordxmen2k/query-again

**Bold marks in the description**
- Important word: **composes**
- Important sentence: **Composition is a property of the loop, not of the read-out.**

**Related identifiers**
- Is supplement to / is part of: https://github.com/lordxmen2k/query-again (package, tests, measurements, paper source)
- Cites: 10.5281/zenodo.25613414 — *A Hard Drive Is All You Need; a CPU Is All It Takes* (prior art, cited in paper/refs.tex and research/source_ledger.md)
- References: the rows of research/source_ledger.md

**Files**
- \`output/query-again.pdf\` — the paper, US letter, two columns, 25 pages
- repository archive — \`loopread/\` (the three read-outs), \`tools/\` + \`eval/\` (the measurements), \`tests/\`, \`figures/\`, \`paper/\` (LaTeX source and build gates), \`examples/\`, \`docs/\`
