"""Tokenise, sentence-split, vocabulary."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9']+")
_BOUNDARY = re.compile(r"[.!?]+|\n+")


def tokenise(text):
    return _WORD.findall(text.lower())


def split_sentences(text):
    """A list of token lists: boundaries are . ! ? and newlines."""
    out = []
    for chunk in _BOUNDARY.split(text):
        toks = _WORD.findall(chunk.lower())
        if toks:
            out.append(toks)
    return out


def read_sentences(path):
    with open(path, "r", encoding="utf-8") as f:
        return split_sentences(f.read())
