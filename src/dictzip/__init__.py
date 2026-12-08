"""Substring-dictionary compressor with a shipped-byte budget.

The compressor ships a phrase table with every deployment and encodes text by
replacing the longest matching phrase at each position with a single code.
Only the serialised table is shipped, so the JSON byte length of the model is a
hard budget.  ``fit`` grows the table greedily: starting from sample statistics,
it repeatedly adds the phrase that buys the most token savings per additional
shipped byte.  Entries longer than one code travel together with their own
characters, which is exactly the cost the size check sees.

Everything is deterministic: fixed ordering, integer/floating comparisons with
a lexicographic tie-break, and no randomness, so fitting a corpus twice yields
the same table and compressing a corpus twice yields the same length.
"""

from __future__ import annotations

import json
import re

SIZE_MAX = 352
_MIN_LEN = 4
_MAX_LEN = 10
_POOL_MAX = 300
_MIN_COUNT = 2


def _candidate_counts(texts):
    counts = {}
    for text in texts:
        size = len(text)
        for length in range(_MIN_LEN, _MAX_LEN + 1):
            for start in range(0, size - length + 1):
                piece = text[start:start + length]
                counts[piece] = counts.get(piece, 0) + 1
    return counts


def _regex(table):
    """Longest-first alternation reproduces greedy longest-match semantics."""
    if not table:
        return None
    ordered = sorted(table, key=lambda piece: (-len(piece), piece))
    return re.compile("|".join(re.escape(piece) for piece in ordered))


def _tokens(text, rx):
    """Number of output units: one per match, one per unmatched character."""
    if rx is None:
        return len(text)
    tokens = 0
    position = 0
    for match in rx.finditer(text):
        tokens += (match.start() - position) + 1
        position = match.end()
    return tokens + (len(text) - position)


def _serialized_size(table):
    return len(json.dumps({"table": list(table)}, sort_keys=True,
                          separators=(",", ":")).encode("utf-8"))


def _fit(texts):
    counts = _candidate_counts(texts)
    ranked = sorted(
        counts.items(),
        key=lambda item: (-(item[1] * (len(item[0]) - 1)), -len(item[0]), item[0]),
    )
    pool = [piece for piece, count in ranked[:_POOL_MAX] if count >= _MIN_COUNT]
    occurrence = {piece: [i for i, text in enumerate(texts) if piece in text]
                  for piece in pool}

    table = []
    rx = None
    toks = [len(text) for text in texts]
    table_size = _serialized_size(table)

    while True:
        best = None
        best_score = 0.0
        for piece in pool:
            if piece in table:
                continue
            trial = table + [piece]
            trial_size = _serialized_size(trial)
            if trial_size > SIZE_MAX:
                continue
            trial_rx = _regex(trial)
            gain = 0
            for index in occurrence[piece]:
                gain += toks[index] - _tokens(texts[index], trial_rx)
            if gain <= 0:
                continue
            score = gain / (trial_size - table_size)
            if (best is None or score > best_score
                    or (score == best_score and piece < best[0])):
                best = (piece, trial_rx, trial_size, gain)
                best_score = score
        if best is None:
            break
        piece, rx, table_size, _gain = best
        table.append(piece)
        for index in occurrence[piece]:
            toks[index] = _tokens(texts[index], rx)

    return {"table": table}


def fit(samples):
    return _fit([str(sample["text"]) for sample in samples])


def score(model, queries):
    rx = _regex(model["table"])
    return [max(1, _tokens(str(query["text"]), rx)) for query in queries]


def serialize(model):
    return json.dumps(model, sort_keys=True, separators=(",", ":")).encode("utf-8")


def deserialize(data):
    return json.loads(data.decode("utf-8"))
