# Source ledger

| # | Source | Identifier / locator | What it supports |
|---|---|---|---|
| 1 | Merity et al., *Pointer Sentinel Mixture Models* — the WikiText-103 corpus | https://blog.einstein.ai/the-wikitext-long-term-dependency-language-modeling-dataset/ | the corpus of the language-model arm |
| 9 | WikiText-103 raw-v1 training shard 00, Hugging Face mirror of the same corpus | https://huggingface.co/datasets/Salesforce/wikitext (wikitext-103-raw-v1/train-00000-of-00002.parquet, 156,987,808 bytes, sha256 checked on download) ; the first build read data/wt103_1m.txt, the first 1,000,000 words of the same training split in its original tokenisation (@-@, <unk>) | the tokenised stream of tools/eval_lm.py: arms of 1, 2 and 4 million tokens and the test block after the 4M prefix |
| 2 | G. E. N. Mc Kenzie, *A Hard Drive Is All You Need; a CPU Is All It Takes* (Tico Internet LLC, 2026) | DOI 10.5281/zenodo.25613414 ; https://github.com/lordxmen2k/hard-drive-all-you-need | prior art only: a dictionary, its associations and a B-tree in one file, built in one pass on two CPU cores. No code, data or result from it is used here. |
| 3 | The deep-research report that named the setting | /workspace/mavis-deep-research/20261225_162000_looped-novel-mechanism/final_turn_001.md, Section 5, last paragraph | the sentence "looping the read-out of a non-neural retrieval model, querying a dictionary and its B-tree again after each read" that this study was opened to test; also the dials of Section 3 |
| 4 | SAG2: embedding-free multi-hop retrieval with BM25 and decision models | arXiv:2610.22588 (found by search; to be read in full) | nearest multi-hop retrieval work: iterating a lexical index without an LLM |
| 5 | Iterative Retrieval Refinement | arXiv:2612.26040 (found by search; to be read in full) | a training-free retrieval loop whose decision sets the next retrieval scope |
| 6 | How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models | arXiv:2604.21106 | the phi exponent and the dials this model's loop is mapped onto |
| 7 | How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference | arXiv:2610.40325 | loop scaling, saturation, sharing |
| 8 | Looped Transformers: From Parameter Efficiency to Inference-Time Scaling | arXiv:2612.21644 | selective sharing; the survey framing |

Status: rows 1-3 are used directly. Rows 4-8 are the related-work reading list; every claim
taken from them must be verified against the paper before it enters the manuscript (rule 3 of
the book method: verify every identifier against the publisher record).
