# Related work: five records verified against arXiv

Fetched 2026-12-25 from `http://export.arxiv.org/api/query` (Atom record saved at
`research/raw/arxiv_atom.xml`). Titles, authors, dates and the summaries below are the
publisher's. Every claim the paper makes about these works is taken from the record, not from
memory.

## 4. SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and Decision Models

- arXiv:2610.22588v2, submitted 2026-10-15, revised 2026-11-10
- Yuchao Wu, XingCheng Liang, Guanxian Li
- Abstract record: an embedding-free multi-hop retriever whose only persistent structure is a
  SQLite lexical index built without an LLM. A decision model, given the question and the
  retrieved passages, scores whether a candidate supplies an answer-chain fact; terms
  activated from the top-scoring passages retrieve unvisited passages through the index.
  Reports Recall@10 of 86.62 / 97.43 / 99.00% on 1,000-question subsets of MuSiQue,
  2WikiMultiHopQA and HotpotQA; indexing + retrieval on MuSiQue USD 4.33 against 14.85 for
  SAG. On EnterpriseRAG-Bench, 81.12% document Recall@10, and as the nested corpus grows
  447.5-fold the Recall@5 lead over BM25 alone widens from 7.28 to 14.76 points.
- In this paper: the nearest multi-hop *retrieval* work — it iterates a lexical index without
  an LLM, but a decision model (a learned component) chooses the next query terms, and the
  unit is a passage retrieved for a downstream reader, not a one-file language model whose
  read-out is being iterated. It is cited as the same question ("what can a lexical, non-LLM
  index do in more than one step?") answered at the level of retrieval quality.

## 5. Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products

- arXiv:2612.26040v1, submitted 2026-12-16
- Siqi Du, Zhiyuan Peng, Yuwen Zhang, Wen Shi, Guanchu Wu, Bing Xue
- Abstract record: Iterative Retrieval Refinement (IRR), a training-free loop in which a
  vision-language model's decisions set the scope of the next retrieval. The loop follows a
  label hierarchy coarse-to-fine; each iteration keeps every option within a log-probability
  margin of the most likely one, with the margins chosen jointly on calibration data. With
  an 8B VLM and CLIP, accuracy rises from 28.8% to 55.7% (Amazon customer photos) and from
  40.1% to 50.7% (RP2K); the gain is a recall gain, and a decomposition reports a break-even
  coverage of 77-91%.
- In this paper: the clearest example of a looped *read-out* in another setting — an option
  list filtered at each pass, a margin gate on probabilities, a calibration set that picks
  the margin. That margin gate is the cousin of the odds gate used here; the difference is
  that its loop needs a 8B VLM to make each decision, while the loop in this paper is the
  read-out itself, on a file, with every read counted.

## 6. How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models

- arXiv:2604.21106v4, submitted 2026-04-22, revised 2026-10-28
- Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis
- Abstract record: an iso-depth pretraining sweep over recurrence counts r in {1, 2, 4, 8}
  fits a joint scaling law with recurrence-equivalence exponent phi = 0.46 (full equivalence
  r unique blocks is phi = 1; no capacity gain is phi = 0). Looping adds capacity but less
  than unique blocks at matched compute: at r = 4 a 410M looped model matches a 580M
  non-looped one at the training cost of a 1B one. Truncated backpropagation lowers phi to
  0.38; hyperconnections raise it to 0.65.
- In this paper: the source of the phi exponent and of the dials (recurrence count, shared
  weights) on which the setting is stated. It is about a *trained* looped transformer; this
  study fixes the weights and loops the read-out.

## 7. How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference

- arXiv:2610.40325v1, submitted 2026-10-29
- Chanakya Ekbote, Artidoro Pagnoni, Devendra Singh Sachan, Shruti Bhosale, Mike Lewis,
  Maryam Fazel-Zarandi, Shashank Rajput, Sujan Kumar Gonugondla
- Abstract record: dense decoder-only transformers up to 1B parameters, up to 155B tokens,
  up to 32 loops. Looping the full transformer gives the strongest quality at a fixed
  parameter budget; looping a middle block gives a better return when training FLOPs are
  constrained; gains saturate, reverse, or become unstable as loops are added; loop-specific
  low-rank adapters help, more so with more loops; looping slows decoding proportionally, and
  parallel loop transformers mitigate it.
- In this paper: the empirical statement that adding loops is not uniformly beneficial; the
  loops in this study therefore are not credited with a free gain either — every extra hop
  is paid in page reads and is measured against a one-read table.

## 8. Looped Transformers: From Parameter Efficiency to Inference-Time Scaling

- arXiv:2612.21644v4, submitted 2026-12-14, revised 2026-12-21
- Yulin Li
- Abstract record: a survey that separates two uses of intermediate results — composing
  operations (the intermediate may be essential to the next step yet reveal little about the
  answer) and iterative refinement (each step revises an estimate of the answer) — and
  argues that supervising every pass against the final target can aid refinement but hinder
  generalisation to longer chains of operations.
- In this paper: the survey framing for the composition/refinement split. The loop of this
  study is composition (the state after hop t is the next query), and the world testbed has
  no refinement pass.

## What none of them does

All five pages are about neural components (a trained transformer, a trained decision model,
a VLM). The claim measured here is on the other side: the read-out of a frozen file — a
dictionary, its successor counts and a B+tree — is itself a map, and looping that map, with
the pages of one file as the only state, composes stated relations and is paid for in page
reads. The nearest neighbour is the margin gate of IRR (row 5) and the iterative retrieval
of SAG2 (row 4); neither counts storage in keys and bytes of one file, and neither reports a
one-read table to compare the loop against.
