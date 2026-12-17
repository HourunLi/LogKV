"""Phase 2 observers and optional token destinations for the independent Phase 2.6 replica."""
import numpy as np


def concentration(counts, active):
    used = counts[counts > 0]
    p = np.sort(used / used.sum()) if len(used) else None
    return dict(effective=float(np.exp(-np.dot(p, np.log(p)))) if len(used) else None,
                top1=float(p[-1]) if len(used) else None, top4=float(p[-4:].sum()) if len(used) else None,
                idle=int(active.sum() - len(used)))


def load_shadow(assign, direct, seeds, alive, distance_sq, scale, *, destinations=None):
    """One proposal per unpinned orphan. Only this flush's total load determines eligibility."""
    ids = assign.astype(np.int64)
    load = np.bincount(ids, minlength=len(alive))
    admitted = np.bincount(ids[direct], minlength=len(alive))
    orphan = load - admitted
    active = alive | (load > 0)
    opened = active & ~alive
    if not np.array_equal(np.sort(ids[seeds]), np.flatnonzero(opened)) or np.any(direct[seeds]):
        raise ValueError("seed ownership mismatch")
    movable = ~direct
    movable[seeds] = False
    src = ids[movable]
    cost = distance_sq[movable].astype(np.float64) / scale
    cost[:, ~active] = np.inf
    row = np.arange(len(src))
    base = cost[row, src].copy()
    cost[row, src] = np.inf
    second = cost.min(axis=1) - base
    cost[load[None, :] >= load[src, None]] = np.inf
    dest = cost.argmin(axis=1)
    gap = cost[row, dest] - base
    possible = np.flatnonzero(np.isfinite(gap))
    shadow = load.copy()
    if destinations is not None:
        if np.shares_memory(assign, destinations):
            raise ValueError("shadow destinations must be independent")
        destinations[:] = assign
        offsets = np.flatnonzero(movable)
    moved = 0
    extra = 0.
    for j in possible[np.argsort(gap[possible], kind="stable")]:
        a, b = src[j], dest[j]
        if shadow[a] >= shadow[b] + 2:
            shadow[a] -= 1
            shadow[b] += 1
            moved += 1
            extra += gap[j]
            if destinations is not None:
                destinations[offsets[j]] = b
    if destinations is not None and not np.array_equal(np.bincount(destinations, minlength=len(alive)), shadow):
        raise ValueError("shadow assignments disagree with load trace")

    def median(x):
        return float(np.median(x)) if len(x) else None

    return dict(counts=load.tolist(), direct=admitted.tolist(), orphan=orphan.tolist(),
                opened=np.flatnonzero(opened).tolist(), new_mass=int(load[opened].sum()),
                all_load=concentration(load, active), orphan_load=concentration(orphan, active),
                shadow_counts=shadow.tolist(), shadow_load=concentration(shadow, active),
                movable=len(src), lower=len(possible), moved=moved, extra=extra,
                next_gap=median(second[np.isfinite(second)]), lower_gap=median(gap[possible]))


def observe_load(actual, alive, order, scales, trace, fast, fast_args, *, destinations=None):
    """Read the Torch trace or verify an instrumented fused replay after production readback."""
    import torch

    if actual.shape[0] != 1:
        raise ValueError("Phase 2 requires a single dense sequence")
    if trace:
        direct = trace["direct"][0].cpu().numpy()[:, order[0]]
        distances = trace["distances"][0]
    else:
        details = torch.empty((*actual.shape, 8), device=scales.device, dtype=torch.float32)
        replay = fast(*fast_args, details=details)
        if not np.array_equal(actual, replay.cpu().numpy()):
            raise ValueError("instrumenting fused attach changed assignments")
        direct = details[0, :, :, 1].bool().cpu().numpy()
        x, _, perm, _, mu = fast_args[:5]
        distances = torch.cdist(x[0].float().index_select(1, perm[0]), mu[0].float(),
                                compute_mode="donot_use_mm_for_euclid_dist")
    seeds = [[] for _ in actual[0]]
    if "picks" in trace:
        seeds = [[i for i in lane if i >= 0] for lane in trace["picks"][0].tolist()]
    d2 = distances.square().cpu().numpy()
    return [load_shadow(ids, direct[g], seeds[g], alive[0, g], d2[g], s,
                        destinations=None if destinations is None else destinations[0, g])
            for g, (ids, s) in enumerate(zip(actual[0], scales[0].tolist()))]


class MergeCounts:
    """Observe the exact Beta cuts and tier insertions of the verified ladder replica."""

    def __init__(self, cache, boundary):
        self.cut = boundary
        self.counts = {key: np.zeros((cache.n_groups, cache.K_max), dtype=np.int64)
                       for key in ("beta", "beta_prefix", "tier", "tier_prefix")}
        self.tags = cache.tier_cluster[0].tolist()
        self.ages = cache.level_p_lo[0, :, :, -1].flatten(1).tolist()
        self.jobs = []

    def beta(self, compact, stage, layout, cuts, lanes, lengths):
        import torch
        from litgpt.log_kv_copy_pool import beta_parent_rows

        _, weights, _, parent = beta_parent_rows(compact, layout, cuts)
        children = torch.bincount(parent[weights > 0].long(), minlength=len(stage[2]))
        merged = children >= 2
        hist = merged & (stage[8] < self.cut)
        flags = torch.stack((merged, hist)).cpu().numpy()
        totals = np.add.reduceat(flags, np.cumsum(lengths // 2) - lengths // 2, axis=1)
        for (_, g, c), (n, h) in zip(lanes, totals.T):
            self.counts["beta"][g, c] += n
            self.counts["beta_prefix"][g, c] += h

    def tier_merge(self, g, owner, first):
        self.counts["tier"][g, owner] += 1
        self.counts["tier_prefix"][g, owner] += int(first < self.cut)

    def finish(self, cache):
        # CUDA writes steps at the end of the deferred commit. Read them only here.
        for lanes, lengths, ages, steps in self.jobs:
            inserts = iter(zip(ages.tolist(), steps if isinstance(steps, list) else steps.tolist()))
            for (_, g, c), n in zip(lanes, lengths):
                tags, lo = self.tags[g], self.ages[g]
                for _ in range(n):
                    age, (left, dest) = next(inserts)
                    if left >= 0:
                        owner = tags[left]
                        if owner < 0 or tags[dest] != owner:
                            raise ValueError("invalid shared merge owner")
                        lo[left] = min(lo[left], lo[dest])
                        self.tier_merge(g, owner, lo[left])
                    tags[dest], lo[dest] = c, age
        if self.tags != cache.tier_cluster[0].tolist() or self.ages != cache.level_p_lo[0, :, :, -1].flatten(1).tolist():
            raise ValueError("shared tier insertion trace mismatch")
        return [{k: v[g].tolist() for k, v in self.counts.items()} for g in range(cache.n_groups)]
