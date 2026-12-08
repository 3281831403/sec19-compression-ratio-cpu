"""Starter dictionary compressor.

The compressor ships a substring dictionary with every deploy and encodes text by
replacing dictionary matches with one byte codes.  The dictionary is part of the
service image, so its serialised size is a budget.

This starter keeps the most frequent few hundred substrings, which compresses
almost everything but is far larger than the byte budget allows.
"""

from __future__ import annotations

import json

_MIN_LEN = 4
_MAX_LEN = 12
MAX_ENTRIES = 8


def _candidates(text):
    size = len(text)
    for length in range(_MIN_LEN, _MAX_LEN + 1):
        for start in range(0, size - length + 1):
            yield text[start:start + length]


def fit(samples):
    counts = {}
    for s in samples:
        text = str(s["text"])
        for piece in set(_candidates(text)):
            counts[piece] = counts.get(piece, 0) + 1
    ranked = sorted(
        counts.items(),
        key=lambda item: (-(item[1] * (len(item[0]) - 1)), -len(item[0]), item[0]),
    )
    table = []
    for piece, _count in ranked:
        if len(table) >= MAX_ENTRIES:
            break
        if any(piece in kept or kept in piece for kept in table):
            continue
        table.append(piece)
    return {"table": table}


def _compressed_length(text, table):
    longest = {}
    for piece in table:
        longest.setdefault(piece[0], [])
        longest[piece[0]].append(piece)
    tokens = 0
    index = 0
    size = len(text)
    while index < size:
        best = ""
        for piece in longest.get(text[index], ()):
            if len(piece) > len(best) and text.startswith(piece, index):
                best = piece
        if best:
            tokens += 1
            index += len(best)
        else:
            tokens += 1
            index += 1
    return tokens


def score(model, queries):
    table = model["table"]
    return [_compressed_length(str(q["text"]), table) for q in queries]


def serialize(model):
    return json.dumps(model, sort_keys=True, separators=(",", ":")).encode("utf-8")


def deserialize(data):
    return json.loads(data.decode("utf-8"))

