# Query Again

**Looping the read-out of a non-neural retrieval model.** A file-bound language model — a
dictionary, its associations, and a B-tree in one file — built in one streaming pass on two
CPU cores. The read-out is a lookup; the loop asks the same dictionary again with the word the
last read returned. This repository holds the model (`loopread/`), the measurements
(`tools/`, `eval/`), the tests (`tests/`), and the paper (`paper/`).

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · Apache-2.0.

*Work in progress: the design is in `docs/superpowers/specs/2026-12-25-query-again-design.md`.*
