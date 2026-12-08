"""Public acceptance tests for the dictionary compressor.

The dictionary is serialised and restored before compressing, so only the
shipped entries can produce savings.
"""

from __future__ import annotations

import random

import pytest

import dictzip as mod

QUALITY_MIN = 0.50
SIZE_MAX = 352
CASES = [(91, 0), (92, 1), (93, 2), (94, 3), (95, 0)]
HIDDEN_CASES = [(1001, 0), (1002, 1), (1003, 2), (1004, 3), (1005, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"n_samples": 90, "n_queries": 60, "n_motifs": 8}},
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 300, "n_queries": 150}},
}

MOTIFS = [
    "abcab", "bcabc", "cabca", "ababc", "babca", "cbabc",
    "deffd", "effde", "ffdef", "adfcb", "cfbda", "bcdfa",
    "ghhg", "hghh", "ghhgh", "afca", "fcab", "cabf",
    "eedd", "ddee", "edde", "dbca", "bcad", "cadb",
    "fghg", "ghgf", "hfgf", "aabb", "bbcc", "ccdd",
    "afbg", "bfcg", "cgdh", "dhae", "eahb", "fbgc",
]


def _text(rng, length, motifs):
    return "".join(rng.choice(motifs) for _ in range(length))


def make_workload(seed, dist=0, n_samples=300, n_queries=150, n_motifs=36):
    rng = random.Random(seed)
    motifs = MOTIFS[:n_motifs]
    span = [(6, 10), (5, 8), (8, 12), (6, 8)][dist]
    samples = [{"text": _text(rng, rng.randint(*span), motifs)} for _ in range(n_samples)]
    queries = [{"text": _text(rng, rng.randint(*span), motifs)} for _ in range(n_queries)]
    truth = [q["text"] for q in queries]
    return {"samples": samples, "queries": queries, "truth": truth}


def saving(preds, truth):
    compressed = 0
    raw = 0
    for pred, text in zip(preds, truth):
        compressed += int(pred)
        raw += len(text)
    if raw <= 0:
        return 0.0
    return 1.0 - compressed / raw


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value >= 1


def measure(module, seed, dist=0, n_samples=300, n_queries=150, n_motifs=36):
    workload = make_workload(seed, dist, n_samples, n_queries, n_motifs)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return saving(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=300, n_queries=150):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_medium_text():
    _assert_balanced(91, 0)


def test_short_text():
    _assert_balanced(92, 1)


def test_long_text():
    _assert_balanced(93, 2)


def test_mixed_text():
    _assert_balanced(94, 3)


def test_dictionary_is_deterministic():
    first = measure(mod, 95, 0)
    second = measure(mod, 95, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
