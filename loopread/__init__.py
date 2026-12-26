"""loopread -- a file-bound language model whose read-out can be looped.

The read-out interface is one object: word_id, word, next_dist, score_sentences,
reads, reset.  FileModel answers from a count table in a .loop file; NeuralModel
answers from the learned parameters in a .nn file; both are read through a pager
that counts the pages.
"""
from .infer import Inference
from .model import FileModel, build, UNK, BOS, EOS
from .nn import NeuralModel, build_nn_file

__all__ = ["Inference", "FileModel", "build", "UNK", "BOS", "EOS", "NeuralModel",
           "build_nn_file"]
