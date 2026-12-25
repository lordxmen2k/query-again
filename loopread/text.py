"""Tokenise, sentence-split, vocabulary.

The corpus (WikiText-103) carries placeholder markers, <unk>, where rare words were
collapsed.  A marker is a token — the unknown-word token — not the three letters u-n-k:
split_sentences turns it into the literal string "<unk>", which the model maps to its
UNK id because "<unk>" is never a vocabulary word.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9']+")
_BOUNDARY = re.compile(r"[.!?]+|\n+")
_MARKER = re.compile(r"<unk>", re.IGNORECASE)
_SENTINEL = "\x01"


def _tokens(chunk):
    out = []
    for i, piece in enumerate(chunk.split(_SENTINEL)):
        if i:
            out.append("<unk>")
        out.extend(_WORD.findall(piece.lower()))
    return out


def tokenise(text):
    return _tokens(_MARKER.sub(_SENTINEL, text))


def split_sentences(text):
    """A list of token lists: boundaries are . ! ? and newlines."""
    text = _MARKER.sub(_SENTINEL, text)
    out = []
    for chunk in _BOUNDARY.split(text):
        toks = _tokens(chunk)
        if toks:
            out.append(toks)
    return out


def read_sentences(path):
    with open(path, "r", encoding="utf-8") as f:
        return split_sentences(f.read())
