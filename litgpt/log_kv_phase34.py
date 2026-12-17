"""The J storage shadow and counters shared by the J and B+ experiments."""
import math

import numpy as np
import torch

from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_phase2 import MergeCounts


class SplitShadow(LogStructuredKVCache):
    def early_owner(self, g):
        # Unsegmented attach never uses the reserved centre's segment number. Opening it
        # resets this field (and its host mirror) to zero before the new seed is written.
        return self._semantic_current_segment[0][g][-1] - 1

    def _semantic_append_entries_batched(self, lanes, counts, block, *, replay_cuts=None):
        # The seed and subsequent joins arrive separately. Keep the original contiguous
        # block and centroid reduction order. Only the physical destinations change.
        physical, sizes = [], []
        last = self.K_max - 1
        for (b, g, c), n in zip(lanes, counts):
            if c == self.early_owner(g):
                take = min(n, self.B - self._semantic_level_count(b, g, last, 0))
                if take:
                    physical.append((b, g, last))
                    sizes.append(take)
                    n -= take
            if n:
                physical.append((b, g, c))
                sizes.append(n)
        super()._semantic_append_entries_batched(physical, sizes, block, replay_cuts=replay_cuts)

    def promote(self, g, owner, tags, ages):
        """Move singletons before the normal new-cluster clear. Update the merge observer's CPU mirrors."""
        last = self.K_max - 1
        n, upper, _ = self._semantic_counts[0][g][last]
        free = tags.count(-1)
        if not 0 <= owner < last or not 0 < n <= self.B or upper or free < n:
            raise ValueError(f"invalid J transfer g={g} rows={n} upper={upper} free={free}")
        # Both shared writers fill the lowest free slot first and never remove a tag.
        start = len(tags) - free
        if tags.index(-1) != start:
            raise ValueError("J requires a contiguous free suffix in the shared tier")
        fields = self._semantic_flat_level_fields() + tuple(
            scale.view(-1, scale.size(-1)) for scale in (self.level_k_scale, self.level_v_scale))
        base = self._semantic_lane_base(0, g, last)
        copied = 0
        while copied < n:
            c, offset = divmod(start + copied, self.B)
            size = min(self.B - offset, n - copied)
            dest = self._semantic_lane_base(0, g, c) + (self.L_alloc - 1)*self.B + offset
            # Disjoint contiguous views. No decode, re-encoding, or migration payload buffer.
            for field in fields:
                if field is not None:
                    src = field[base+copied:base+copied+size]
                    dst = field[dest:dest+size]
                    dst.copy_(src)
                    if not torch.equal(dst, src):
                        raise ValueError("J raw transfer mismatch")
            copied += size
        self.tier_cluster[0, g, start:start+n].fill_(owner)
        self._shared_tier_started = True
        tags[start:start+n] = [owner]*n
        ages[start:start+n] = self.level_p_lo[0, g, last, 0, :n].tolist()
        self._set_semantic_level_count(0, g, last, 0, 0)
        return n, free-n


class StorageCounts(MergeCounts):
    """Count actual private outputs and tier insertions on an independent storage shadow."""

    def __init__(self, cache, boundary):
        if (not cache._is_prod_shadow or cache.batch_size != 1 or not cache.shared_tier
                or not cache.real_int8 or cache.L_alloc != 3 or cache.allocate_second_order
                or cache.seg_gap_max != math.inf or cache.seg_block_level or cache.alpha_exact_tokens):
            raise ValueError("expected an independent unsegmented two-private-level direct INT8 shadow")
        super().__init__(cache, boundary)
        self.info = [dict(beta_rows=0, tier_in=0) for _ in range(cache.n_groups)]

    def beta(self, compact, stage, layout, cuts, lanes, lengths):
        super().beta(compact, stage, layout, cuts, lanes, lengths)
        for (_, g, _), n in zip(lanes, lengths):
            self.info[g]["beta_rows"] += int(n)//2

    def finish(self, cache):
        for lanes, lengths, _, _ in self.jobs:
            for (_, g, _), n in zip(lanes, lengths):
                self.info[g]["tier_in"] += int(n)
        return super().finish(cache)


class SplitCounts(StorageCounts):
    """Prepare the split before a J commit."""

    def __init__(self, cache, boundary, assign):
        super().__init__(cache, boundary)
        last = cache.K_max - 1
        for g, ids in enumerate(assign[0]):
            alive = cache._semantic_alive[0][g]
            if not any(alive):
                cold = np.bincount(ids, minlength=cache.K_max)
                if cold[last] or not cold[:last].all():
                    raise ValueError("J requires all but the last centre on the first flush")
                cache._set_semantic_current_segment(0, g, last, int(cold.argmax())+1)
            owner = cache.early_owner(g)
            moved, margin = 0, None
            if not alive[last] and last in ids:
                moved, margin = cache.promote(g, owner, self.tags[g], self.ages[g])
            self.info[g].update(owner=owner, moved=moved, margin=margin, tier_in=moved)
