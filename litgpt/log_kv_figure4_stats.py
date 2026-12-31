"""Figure 4 statistics over real, committed cache members only."""

from bisect import bisect_left
from math import lcm

import numpy as np


def _vectors(*values):
    arrays = []
    for value in values:
        x = np.asarray(value)
        if x.ndim != 1 or (arrays and x.size != arrays[0].size):
            raise ValueError("expected equally sized vectors")
        if x.dtype.kind not in "iuf" or (x.dtype.kind == "f" and not np.all(np.isfinite(x) & (x == np.floor(x)))):
            raise ValueError("expected integer values")
        if x.size and (x.min() < 0 or int(x.max()) >= 2**63):
            raise ValueError("expected nonnegative integer values")
        arrays.append(x.astype(np.int64, copy=False))
    return arrays


class SpanStats:
    """Pool span histograms across snapshots before matching exact masses."""

    def __init__(self):
        self.counts = {s: np.zeros(66, dtype=np.int64) for s in ("LogKV", "Single")}
        self.hist = {s: {} for s in self.counts}

    def add(self, series, w, p_lo, p_hi):
        w, lo, hi = _vectors(w, p_lo, p_hi)
        if series not in self.counts or np.any(w < 1) or np.any(hi - lo < w - 1):
            raise ValueError("invalid series, mass or span")
        self.counts[series] += np.bincount(w.clip(max=65), minlength=66)
        for mass in np.unique(w[(w >= 2) & (w <= 64)]):
            mask = w == mass
            spans, freq = np.unique(hi[mask] - lo[mask], return_counts=True)
            self._add_hist(series, mass, spans, freq)

    def _add_hist(self, series, mass, spans, freq):
        hist = self.hist[series]
        if mass in hist:
            old_spans, old_freq = hist[mass]
            merged = np.union1d(old_spans, spans)
            counts = np.zeros_like(merged)
            counts[merged.searchsorted(old_spans)] = old_freq
            counts[merged.searchsorted(spans)] += freq
            spans, freq = merged, counts
        hist[mass] = spans, freq

    def merge(self, other):
        for series, counts in other.counts.items():
            self.counts[series] += counts
            for mass, (spans, freq) in other.hist[series].items():
                self._add_hist(series, mass, spans, freq)

    def _quantiles(self, series, support, matched, total, percent):
        # Exact integer weights keep CDF equality at a percentile from rounding down.
        counts = self.counts[series]
        scale = lcm(*counts[support].tolist())
        terms = []
        for m in support:
            spans, freq = self.hist[series][m]
            weight = scale // int(counts[m]) * int(matched[m])
            terms.append((spans, np.r_[0, freq.cumsum()], weight))

        def cdf(d):
            return 100 * sum(int(freq[spans.searchsorted(d, side="right")]) * weight for spans, freq, weight in terms)

        distances = range(max(int(spans[-1]) for spans, _, _ in terms))
        return [bisect_left(distances, p * total * scale, key=cdf) for p in percent]

    def rows(self):
        matched = np.minimum(self.counts["LogKV"], self.counts["Single"])
        matched[65] = 0
        rows = []
        for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 65)):
            label = "2" if hi == 2 else "65+" if hi == 65 else f"{lo}-{hi}"
            support = np.flatnonzero(matched[lo : hi + 1]) + lo
            total = int(matched[support].sum())
            for series, counts in self.counts.items():
                n = int(counts[lo : hi + 1].sum())
                if hi == 65 and series == "Single" and not n:
                    continue
                row = dict(bin=label, series=series)
                percent = (10, 25, 50, 75, 90)
                quantiles = [None] * len(percent)
                if total:
                    quantiles = self._quantiles(series, support, matched, total, percent)
                row.update({f"p{p}": q for p, q in zip(percent, quantiles)})
                rows.append(dict(row, n=n, matched=total))
        return rows


class TrafficStats:
    """Each add covers a complete document, layer and KV group."""

    def __init__(self, edges):
        (self.edges,) = _vectors(edges)
        if not self.edges.size or self.edges[0] == 0 or np.any(np.diff(self.edges) <= 0):
            raise ValueError("distance upper bounds must be positive and increasing")
        self.docs = {}
        self.tokens = np.zeros((self.edges.size, 3), dtype=np.int64)

    def add(self, doc_id, positions, batches, clusters, final_w, length):
        pos, batch, cluster, w = _vectors(positions, batches, clusters, final_w)
        if (
            not isinstance(length, (int, np.integer))
            or not 0 < int(length) < 2**63
            or np.any(pos >= int(length))
            or np.any(w < 1)
        ):
            raise ValueError("invalid document length, position or final mass")
        if np.unique(pos).size != pos.size:
            raise ValueError("duplicate first admission")
        if not pos.size:
            return

        # In cluster-major order, later admissions start after the whole batch, across all distances.
        distance = np.searchsorted(self.edges, int(length) - pos)
        order = np.lexsort((distance, batch, cluster))
        d, b, c = distance[order], batch[order], cluster[order]
        new_cluster = np.diff(c) != 0
        new_batch = new_cluster | (np.diff(b) != 0)
        start = np.r_[0, np.flatnonzero(new_batch | (np.diff(d) != 0)) + 1]
        ends = np.r_[start[1:], pos.size]
        cluster_end = np.r_[np.flatnonzero(new_cluster) + 1, pos.size]
        batch_end = np.r_[np.flatnonzero(new_batch) + 1, pos.size]
        flow = cluster_end[cluster_end.searchsorted(ends)] - batch_end[batch_end.searchsorted(ends)]
        count = ends - start
        sums = np.add.reduceat(np.log2(w[order]), start)
        d, b = d[start], b[start]

        # One vote per observed cluster. For observed values <= a linear quantile,
        # the lower order statistic gives the same split, including ties.
        order = np.lexsort((flow, b, d))
        order = order[d[order] < self.edges.size]
        if not order.size:
            return
        d, b, flow = d[order], b[order], flow[order]
        first = np.r_[0, np.flatnonzero((np.diff(d) != 0) | (np.diff(b) != 0)) + 1]
        size = np.diff(np.r_[first, order.size])
        group = np.repeat(np.arange(first.size), size)
        q1 = flow[first + (size - 1) // 3]
        q2 = flow[first + 2 * (size - 1) // 3]
        tier = (flow > q1[group]).astype(int) + (flow > q2[group])
        index = group * 3 + tier
        n = np.bincount(index, weights=count[order], minlength=3 * first.size).reshape(-1, 3).astype(np.int64)
        y = np.bincount(index, weights=sums[order], minlength=3 * first.size).reshape(-1, 3)
        valid = (n > 0).all(axis=1)
        bins = d[first[valid]]
        np.add.at(self.tokens, bins, n[valid])
        if doc_id not in self.docs:
            self.docs[doc_id] = np.zeros((self.edges.size, 4))
        np.add.at(self.docs[doc_id][:, :3], bins, y[valid] / n[valid])
        np.add.at(self.docs[doc_id][:, 3], bins, 1)

    def merge(self, other):
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("distance upper bounds must match")
        self.tokens += other.tokens
        for doc_id, sums in other.docs.items():
            if doc_id in self.docs:
                self.docs[doc_id] += sums
            else:
                self.docs[doc_id] = sums.copy()

    def rows(self):
        rows = []
        for i, edge in enumerate(self.edges):
            docs = [doc[i] for doc in self.docs.values() if doc[i, 3]]
            means = np.mean([d[:3] / d[3] for d in docs], axis=0).tolist() if docs else [None] * 3
            low, medium, high = means
            n_low, n_medium, n_high = self.tokens[i].tolist()
            rows.append(
                dict(
                    distance=int(edge),
                    low=low,
                    medium=medium,
                    high=high,
                    groups=int(sum(d[3] for d in docs)),
                    n_low=n_low,
                    n_medium=n_medium,
                    n_high=n_high,
                    documents=len(docs),
                )
            )
        return rows
