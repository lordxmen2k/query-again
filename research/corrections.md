# Corrections

What had to be corrected in this study, including the author’s own assumptions, in
the order they were found.

| # | date | what was wrong | what is right | where |
|---|---|---|---|---|
| 1 | 2026-12-25 | the previous paper of this series (hard-drive-all-you-need, refs.tex) cites Chiu & Rush, *Scaling hidden Markov language models*, as arXiv:2011.04700 | arXiv:2011.04700 resolves to Bilitewski, Bhattacharjee & Moessner, *Classical many-body chaos with and without quasiparticles*; the correct identifier is arXiv:2011.04640 (verified 2026-12-25 on the arXiv Atom API). The previous repository is left untouched; this paper cites 2011.04640. | paper/refs.tex, in this repo |
| 2 | 2026-12-25 | the mixture read-out was described as $L_3p_3+(1-L_3)[L_2p_2+(1-L_2)p_1]$ while the code interpolates the relative frequencies: $p_2=L_2q_2+(1-L_2)p_1$, $p_3=L_3q_3+(1-L_3)p_2$ | the description in Section 2 follows the code; the ablation numbers (mixture 376.7, interpolated bigram 409.2, unigram 812.0 at 1M) are unaffected, they were always computed by the code | paper/sec2_setting.tex |
| 3 | 2026-12-25 | in the first run of tools/eval_seeds.py the gold-word lookups were charged to the query, because the dictionary literal evaluated recall_gold() before reading the pager counter: reads of 11/26/55 at h=1/2/3 instead of 9/22/47 (degree 2) | reads are captured before the gold check, as Section 2.4 states and as tools/eval_world.py always did; the sweep was rerun from scratch and eval/seeds.json replaced. The policy comparison was unaffected (the gold check costs the same for every policy) but every read count was | tools/eval_seeds.py |
| 4 | 2026-12-25 | the first plan said the dev fold could report a discount | the fold shares articles with the table; the fold compares variants, the held-out block reports | tools/probe_smoothing.py, Section 6 |
| 5 | 2026-12-25 | the first build of the tokeniser matched token strings after lowercasing and turned the corpus marker <unk> into the word “unk” | the marker is the model’s unknown token; a test pins it | loopread/text.py, tests |
| 6 | 2026-12-25 | the first build used a mixture read-out as default | interpolated absolute discounting is the default; the mixture is an ablation | loopread/model.py |
| 7 | 2026-12-25 | the first controller gate was on the absolute top-1 probability | a discounted read-out’s top-1 mass on a stated fact is about 0.25, so the cell never fires; the gate is on the ratio of the two best successors | loopread/readout.py |
