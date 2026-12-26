# Read-outs: the one interface this repository instruments

Everything measured here is measured through one small object.  A *read-out* answers
the next-word distribution of a context and reports the pages it read to do so.

## The contract

    obj.word_id(word)            -> int or None (unknown)        dictionary
    obj.word(wid)                -> str or None
    obj.next_dist(ctx)           -> float64 vector, len = vocab   p(. | ctx)
    obj.score_sentences(sents)   -> (nats, tokens)                corpus scoring
    obj.reads                    -> int                           pages read so far
    obj.reset()                                                  zero the counter
    obj.vocab                    -> int

ctx is a tuple of one or two word ids (the last words of the context).  A sentence is
scored as [BOS] + ids + [EOS], the gold check is never charged to the query, and the
loop functions in loopread/readout.py --- one_hop, one_hop_adaptive, loop,
loop_controlled, recall_gold --- know nothing else about the object.

Reads are the pages fetched through loopread.store.Pager.  A file opened with
cache=0 charges every page access; cache=N keeps N pages in an LRU dictionary (the
page itself is the unit).  The default of Inference is 256 pages = 1 MiB, which is
the cache the language-model arm reports as "cached".

## The two read-outs shipped here

| | count read-out (loopread.model.FileModel) | learned read-out (loopread.nn.NeuralModel) |
|---|---|---|
| file | .loop: dictionary, inverse, B+tree of contexts, two dense count arrays | .nn: header page, vocabulary, float16 tensors of a decoder-only transformer |
| answer | interpolated absolute discounting over counts of the last one and two words | softmax of a 2-layer transformer over a window (tie of the embedding) |
| read cost of one call | a path in the B+tree plus a skim of the continuation counts (~4 pages per token on the 4M arm with a 256-page cache) | every tensor of the model, once per call: 184 pages for the 4k-vocab text model, 66 for a world model (cache=0) |
| size on disk | grows with the corpus (100.8 MB at 4M tokens, 20k vocab) | fixed by width/depth/vocab: 195 pages, 798,720 B (4k vocab, 64 wide, two layers, ctx 32); 68 pages, 278,528 B for a 207-word world |
| build | one streaming pass (tools/eval_lm.py, tools/eval_seeds.py) | one AdamW training run (tools/train_nn.py, needs torch; inference does not) |

Both are in tests/test_nn.py and tests/test_loopread.py and both are driven by the
same scripts: tools/eval_seeds.py / tools/eval_nn_world.py for the worlds,
tools/eval_lm.py / tools/eval_lm_cross.py and tools/eval_nn_lm.py for text, and
tools/eval_kg.py for the FB15k-237 knowledge graph.  A third object, loopread.knn.KnnIndex
(the explicit kNN datastore built by tools/build_knn.py), is not a read-out: it is a
retriever that the learned read-out can be interpolated with (tools/eval_knn_lm.py),
with its own pager and its own counted reads.

## Adding a third read-out

Implement the contract, keep the page reads honest (route every byte through a
Pager, or count the reads you make explicitly), and put it in the loop:

    from loopread.readout import loop, loop_controlled, recall_gold
    state = loop(my_readout, start_id, rel_ids, beam=2)
    print(recall_gold(my_readout, state, gold_words))

The gate in one_hop_adaptive only looks at the top-2 probabilities and their ratio,
so it applies unchanged to any distribution; rho = 0 is a fixed beam 2 and rho > 1 is
a beam 1.  The stop rule fires when the top word is one of the relation words.

## What to report with a read-out

1. next-word quality on held-out text: nats/token, or recall of the gold set on a
   relational world, per hop and per beam.
2. page reads per answer and per token, with the cache size named, and the size of
   the file in bytes, pages, keys.
3. top-1 mass against whether the top word was right (the calibration of the
   read-out's own confidence); it is not a probability of correctness.
4. for a loop: the cycle/basin structure of f(w) = argmax p(. | w) over the
   vocabulary (tools/eval_lm_loop.py, tools/eval_nn_lm.py).
