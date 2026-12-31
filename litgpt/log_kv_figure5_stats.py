"""Paired document statistics for frozen Figure 5 replay."""

import csv
from bisect import bisect_left

import numpy as np

from litgpt.log_kv_figure4_stats import _vectors

BINS = ("2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+")


class Figure5Stats:
    def __init__(self):
        self.logits = {}  # (document, exact mass) -> [route, count/error sum]
        self.outputs = {}  # (document, layer) -> [route, numerator/denominator]

    def add(self, doc, layer, pair):
        """Accumulate one KV group for both routes before matching or normalizing."""
        squares = np.array([route[2:] for route in pair], dtype=np.float64)
        if squares.shape != (2, 2) or not np.isfinite(squares).all() or np.any(squares < 0):
            raise ValueError("expected two finite, nonnegative pairs of squared norms")
        self.outputs.setdefault((doc, layer), np.zeros((2, 2)))[:] += squares
        for side, (masses, errors, _, _) in enumerate(pair):
            (w,) = _vectors(masses)
            errors = np.asarray(errors)
            if np.any(w < 1) or w.shape != errors.shape or not np.isfinite(errors).all() or np.any(errors < 0):
                raise ValueError("expected positive masses and one finite absolute error per summary")
            keep = w > 1
            masses, ids, counts = np.unique(w[keep], return_inverse=True, return_counts=True)
            sums = np.bincount(ids, weights=errors[keep])
            for mass, count, total in zip(masses.tolist(), counts, sums):
                self.logits.setdefault((doc, mass), np.zeros((2, 2)))[side] += count, total

    def merge(self, other):
        for dest, source in ((self.logits, other.logits), (self.outputs, other.outputs)):
            for key, values in source.items():
                dest.setdefault(key, np.zeros((2, 2)))[:] += values

    def write(self, output, seed):
        docs = sorted({doc for doc, _ in self.outputs})
        layers = sorted({layer for _, layer in self.outputs})
        matched = {(doc, label): np.zeros(3) for doc in docs for label in BINS}
        for (doc, mass), values in self.logits.items():
            counts, sums = values.T
            weight = counts.min()
            if weight:
                label = BINS[bisect_left((2, 4, 8, 16, 32, 64), mass)]
                row = matched[doc, label]
                row[0] += weight
                row[1:] += weight * sums / counts

        logits = {}
        for key, (count, a, b) in matched.items():
            logits[key] = (a / count, b / count, int(count)) if count else (None, None, 0)
        outputs = {}
        for key, values in self.outputs.items():
            num, den = values.T
            outputs[key] = np.sqrt(num / den) if den.min() > 0 else (None, None)

        output.mkdir(parents=True, exist_ok=True)
        _write_panel(output, seed, "a", "bin", docs, BINS, logits)
        _write_panel(output, seed, "b", "layer", docs, layers, outputs)


def _write_panel(output, seed, panel, axis, docs, ticks, values):
    with (output / f"fig5{panel}_documents.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["document", axis, "semantic", "shuffled"] + (["matched"] if panel == "a" else []))
        for doc in docs:
            for tick in ticks:
                writer.writerow((doc, tick, *values[doc, tick]))

    with (output / f"fig5{panel}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [axis, "semantic", "shuffled", "delta", "lo", "hi", "n"]
            + ["semantic_lo", "semantic_hi", "shuffled_lo", "shuffled_hi"]
        )
        for tick in ticks:
            pairs = np.array([values[d, tick][:2] for d in docs if values[d, tick][0] is not None])
            n = len(pairs)
            a, b, delta = (None,) * 3
            lo, hi, a_lo, a_hi, b_lo, b_hi = (None,) * 6
            if n:
                a, b = pairs.mean(axis=0)
                delta = b - a
            if n > 1:
                # Reuse the same document draws across routes and ticks with common support.
                draws = np.random.default_rng(seed).integers(n, size=(5000, n))
                sa, sb = pairs[draws].mean(axis=1).T
                intervals = np.percentile([sb - sa, sa, sb], [2.5, 97.5], axis=1).T
                (lo, hi), (a_lo, a_hi), (b_lo, b_hi) = intervals
            writer.writerow((tick, a, b, delta, lo, hi, n, a_lo, a_hi, b_lo, b_hi))
