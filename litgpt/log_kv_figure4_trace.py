"""Figure 4 diagnostic for a single document, outside the inference memory budget."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

from litgpt.log_kv_copy_pool import beta_parent_rows


def _committed(cache):
    if getattr(cache, "_semantic_defer_scalars", False):
        raise RuntimeError("read Figure 4 only after the deferred commit")


def snapshot(cache):
    """Yield mass, bounds and actual owner of every live ladder row per KV group."""
    _committed(cache)
    if not (cache.batch_size == 1 and cache.shared_tier and cache.alpha_swap_policy == "p3"
            and cache.ablation in ("none", "single_cluster")):
        raise ValueError("Figure 4 requires a single P3 or A2 document")
    counts = np.asarray(cache._semantic_counts[0])
    tags = cache.tier_cluster[0].cpu().numpy()
    weight, lo, hi, pad = (field[0].cpu().numpy() for field in
                           (cache.level_w, cache.level_p_lo, cache.level_p_hi, cache.pad_mask))
    for g in range(cache.n_groups):
        live = np.arange(cache.B) < counts[g, ..., None]
        owner = np.broadcast_to(np.arange(cache.K_max, dtype=np.int16)[:, None, None], live.shape).copy()
        owner[:, -1] = tags[g].reshape(cache.K_max, cache.B)
        live[:, -1] = owner[:, -1] >= 0
        live &= ~pad[g] & (weight[g] > 0)
        yield weight[g][live], lo[g][live], hi[g][live], owner[live]


class MemberTrace:
    """Record each first admission once. A merged row's minimum is its persistent ID."""

    def __init__(self, cache, length):
        if not (cache.batch_size == 1 and cache.shared_tier and cache.real_int8 and cache.ablation == "none"
                and cache.alpha_swap_policy == "p3" and cache._semantic_attach_one_transfer
                and cache._semantic_hard_cap() == np.inf and not cache.token_count
                and not np.any(cache._semantic_n_total) and getattr(cache, "_phase2_merges", None) is None):
            raise ValueError("member tracing requires a fresh, single-document P3 attach cache")
        self.cache = cache
        self.original = cache._semantic_attach_commit
        self.batch = 0
        self.batches = np.full(length, -1, dtype=np.int32)
        self.clusters = np.full((cache.n_groups, length), -1, dtype=np.int8)
        self.roots = np.tile(np.arange(length, dtype=np.int32), (cache.n_groups, 1))
        self.tags = np.full(cache.tier_cluster.shape[1:], -1, dtype=np.int16)
        self.ages = np.full_like(self.tags, -1, dtype=np.int32)
        self.links = []
        self.jobs = []

    @property
    def nbytes(self):
        """Persistent CPU arrays, (4 + 5G)N + 6GKB bytes per layer."""
        return sum(x.nbytes for x in (self.batches, self.clusters, self.roots, self.tags, self.ages))

    def __enter__(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.cache, "_phase2_merges", self, create=True))
            stack.enter_context(patch.object(self.cache, "_semantic_attach_commit", self._commit))
            self.hooks = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.hooks.close()
        self.links.clear()
        self.jobs.clear()

    def _commit(self, assign, order, counts, k_raw, v, positions, positions_host, *, record, group=None):
        if group is not None or self.cache._replaying_updates:
            raise ValueError("grouped or replayed admissions are unsupported")
        # The previous flush has completed its deferred shared writes and the next
        # attach decision already waited for the stream. No per-Beta CPU readback.
        self._drain()
        n = counts[0]
        pos = np.asarray(positions_host[0])[order[0, :n]]
        if (np.any(pos < 0) or np.any(pos >= self.batches.size) or np.any(np.diff(pos) <= 0)
                or np.any(self.batches[pos] >= 0)):
            raise ValueError("invalid or duplicate first admission")
        self.batches[pos] = self.batch
        self.clusters[:, pos] = assign[0, :, :n]
        self.batch += 1
        self.original(assign, order, counts, k_raw, v, positions, positions_host, record=record)

    def beta(self, compact, stage, layout, cuts, lanes, lengths):
        indices, weights, _, rows = beta_parent_rows(compact, layout, cuts)
        groups = np.repeat([g for _, g, _ in lanes], (lengths + 3) // 4)
        child = compact[8][indices].masked_fill(weights <= 0, -1)
        self.links.append((groups, torch.stack((child, stage[8][rows]))))

    def _drain(self):
        if self.links:
            groups, pairs = zip(*self.links)
            child, root = torch.cat(pairs, dim=1).cpu().numpy()
            row, col = np.nonzero((child >= 0) & (child != root))
            self.roots[np.concatenate(groups)[row], child[row, col]] = root[row, col]
            self.links.clear()
        if not self.jobs:
            return
        if getattr(self.cache, "_shared_tier_queue", None):
            raise RuntimeError("pending shared writes in a nested attach commit")
        tags, ages = self.tags, self.ages
        incoming = torch.cat([job[2] for job in self.jobs]).tolist()
        steps = torch.cat([torch.as_tensor(job[3]) for job in self.jobs]).tolist()
        inserts = iter(zip(incoming, steps, strict=True))
        for lanes, lengths, _, _ in self.jobs:
            for (_, g, c), n in zip(lanes, lengths, strict=True):
                for _ in range(n):
                    age, (left, dest) = next(inserts)
                    if left >= 0:
                        if tags[g, left] < 0 or tags[g, left] != tags[g, dest]:
                            raise ValueError("invalid shared merge owner")
                        low, high = sorted((ages[g, left], ages[g, dest]))
                        self.roots[g, high] = ages[g, left] = low
                    tags[g, dest], ages[g, dest] = c, age
        self.jobs.clear()

    def members(self, g, entries):
        """Return sorted positions, first batches, initial clusters and final masses."""
        pos, roots, mass = self.member_roots(g, entries)
        return pos, self.batches[pos], self.clusters[g, pos], mass[roots]

    def member_roots(self, g, entries):
        """Return sorted admissions, their final row minima, and mass by minimum."""
        _committed(self.cache)
        self._drain()
        tags, ages = self.tags[g], self.ages[g]
        actual = self.cache.level_p_lo[0, g, :, -1].flatten().cpu().numpy()
        if (not np.array_equal(tags, self.cache.tier_cluster[0, g].cpu().numpy())
                or np.any(ages[tags >= 0] != actual[tags >= 0])):
            raise ValueError("shared tier trace mismatch")
        w, lo, hi, owner = entries
        pos = np.flatnonzero(self.batches >= 0)
        parent = self.roots[g]
        if np.any(parent[pos] < 0) or np.any(parent[pos] > pos):
            raise ValueError("a merged row must point to its minimum position")
        while not np.array_equal(parent, ancestor := parent[parent]):
            parent = ancestor
        roots = parent[pos]
        mass = np.bincount(roots, minlength=len(parent))
        last = np.full_like(parent, -1)
        np.maximum.at(last, roots, pos)
        clusters = self.clusters[g]
        if (not np.array_equal(np.flatnonzero(mass), np.sort(lo)) or not np.array_equal(mass[lo], w)
                or not np.array_equal(last[lo], hi) or not np.array_equal(clusters[lo], owner)
                or not np.array_equal(clusters[pos], clusters[roots])):
            raise ValueError("member trace does not match snapshot mass, bounds or owner")
        return pos, roots, mass
