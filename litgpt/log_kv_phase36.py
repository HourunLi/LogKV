"""B+ shadow for Phases 3.6b and 3.7. Change storage only after B commits its routing decision."""
import numpy as np
import torch

from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_phase34 import StorageCounts
from litgpt.log_kv_shared import _take, _tier


class DirectShadow(LogStructuredKVCache):
    def _semantic_append_entries_batched(self, lanes, counts, block, *, replay_cuts=None):
        # The seed and the rest of its lane arrive separately, both in position order.
        # Do not change the original block used for the centroid update.
        keep = np.ones(len(block[0]), dtype=bool)
        private, sizes = [], []
        start = 0
        for lane, n in zip(lanes, counts):
            _, g, c = lane
            sent = self.direct_positions[g]
            take = min(n, self.B - len(sent)) if c == self.direct_owner[g] else 0
            if take:
                span = slice(start, start+take)
                rows = _take(block, span)
                # Ordinary shared-tier insertion, including same-owner merges when full.
                _tier(self, lane, rows, [], None)
                sent.extend(rows[8].tolist())
                self._phase2_merges.info[g]["direct"] += take
                keep[span] = False
            if n > take:
                private.append(lane)
                sizes.append(n-take)
            start += n
        if private:
            if not keep.all():
                block = _take(block, torch.as_tensor(np.flatnonzero(keep), device=block[0].device))
            super()._semantic_append_entries_batched(private, sizes, block, replay_cuts=replay_cuts)


class DirectCounts(StorageCounts):
    def __init__(self, cache, boundary, assign):
        super().__init__(cache, boundary)
        if not hasattr(cache, "direct_owner"):
            cold = [np.bincount(ids, minlength=cache.K_max) for ids in assign[0]]
            if any(not load.all() for load in cold) or np.any(cache._semantic_alive):
                raise ValueError("B+ requires a cold start with every centre opened")
            cache.direct_owner = [int(x.argmax()) for x in cold]
            # Bounded CPU diagnostic trace. Only the owner and count govern the policy.
            cache.direct_positions = [[] for _ in cold]
        self.positions = cache.direct_positions
        for g, owner in enumerate(cache.direct_owner):
            self.info[g].update(owner=owner, direct=0, early_merges=0)

    def tier_merge(self, g, owner, first):
        super().tier_merge(g, owner, first)
        # The direct cohort is an initial segment of this owner. A merge touches
        # it iff the oldest member of the resulting row belongs to the cohort.
        if owner == self.info[g]["owner"] and first in self.positions[g]:
            self.info[g]["early_merges"] += 1

    def cohort(self, g, owners, index, blocks, baseline, shadow, width):
        """Compare exactly the same original tokens, including INT8 singleton error."""
        info = self.info[g]
        owner = info["owner"]
        early = sorted(p for p, c in owners.items() if c == owner)[:width]
        if not early or self.positions[g] != early:
            raise ValueError("B+ did not write the earliest members exactly once")
        info["sent"] = len(early)
        offsets = [divmod(index[p], len(blocks[0][0])) for p in early]
        for arm, state in (("B", baseline), ("BP", shadow)):
            lookup = {p: row for row in state.summaries if row.cluster == owner for p in row.members}
            rows = [lookup[p] for p in early]
            if arm == "BP" and any(r.level != 2 for r in rows):
                raise ValueError("B+ early member outside the shared tier")
            merged = np.array([r.w > 1 for r in rows])
            info[arm+"_single"] = int((~merged).sum())
            for col, q in enumerate("kv"):
                raw = np.asarray([blocks[f][col][i] for f, i in offsets], dtype=np.float64)
                stored = np.asarray([getattr(r, "vec_"+q) for r in rows], dtype=np.float64)
                error = np.square(raw-stored).sum(axis=1)
                info[arm+"_early_"+q+"_sse"] = float(error.sum())
                if arm == "BP":
                    info["early_"+q+"_energy"] = float(np.square(raw).sum())
                    info["BP_merged_"+q+"_sse"] = float(error[merged].sum())
        return info
