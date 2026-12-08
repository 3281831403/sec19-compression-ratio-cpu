"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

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


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
