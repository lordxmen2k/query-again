"""loopread — a file-bound language model whose read-out can be looped."""
from .infer import Inference
from .model import FileModel, build, UNK, BOS, EOS

__all__ = ["Inference", "FileModel", "build", "UNK", "BOS", "EOS"]
