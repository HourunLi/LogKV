"""Read-time copy-pool subtraction for the direct INT8 inference diagnostic."""

from collections import Counter

import numpy as np
import torch

from litgpt.log_kv_int8 import decode


class CopyPoolRecenter:
    def __init__(self, cache):
        if not (cache.real_int8 and cache.copy_pool_tokens and cache.copy_pool_policy == "per_token"
                and cache.semantic_anchor_mode == "post_rope_mean" and cache.copy_pool_logit_bias == 0
                and cache.max_seq_length <= torch.iinfo(torch.int32).max):
            raise ValueError("re-center requires direct INT8, post-RoPE per_token copies, int32 positions and alpha=1")
        self.owner_lo = torch.full_like(cache.alpha_pos, -1, dtype=torch.int32)
        self.phase = "prefill"
        self.stats = Counter()

    def before_flush(self, cache):
        self.previous_pos = cache.alpha_pos.masked_fill(~cache.alpha_valid, -1)
        self.links = []

    def record_links(self, cache, lanes, lengths, child, parent):
        from litgpt.log_kv_cache import _upload

        lane = np.repeat([b * cache.n_groups + g for b, g, _ in lanes], lengths).astype(np.int32)
        lane = _upload(lane, child.device)[:, None].expand_as(child)
        self.links.append(torch.stack((lane, child, parent), -1).reshape(-1, 3))

    def after_flush(self, cache):
        # Each absorbed minimum points to a strictly smaller minimum. A row's
        # physical slot may already have been reused by the end of this flush.
        redirects = [{} for _ in range(cache.batch_size * cache.n_groups)]
        if self.links:
            for lane, child, parent in torch.cat(self.links).tolist():
                if child >= 0 and child != parent:
                    if not 0 <= parent < child or child in redirects[lane]:
                        raise RuntimeError(f"invalid re-center merge in lane {lane}: {child} -> {parent}")
                    redirects[lane][child] = parent
        self.links.clear()

        width = cache.copy_pool_tokens
        live_pos = cache.alpha_pos.masked_fill(~cache.alpha_valid, -1)
        previous, old_owners, live = torch.stack((self.previous_pos, self.owner_lo, live_pos)).cpu().numpy()
        del self.previous_pos
        owners = np.full(live.shape, -1, dtype=np.int32)
        for lane, (old, roots, new, dest) in enumerate(zip(
                *(x.reshape(-1, width) for x in (previous, old_owners, live, owners)))):
            old_by_pos = {int(pos): int(root) for pos, root in zip(old, roots) if pos >= 0}
            links = redirects[lane]
            present = set()
            for slot in np.flatnonzero(new >= 0):
                pos = int(new[slot])
                if pos in present:
                    raise RuntimeError(f"duplicate live copy in lane {lane}: {pos}")
                present.add(pos)
                root = old_by_pos.get(pos, pos)
                while root in links:
                    root = links[root]
                if not 0 <= root <= pos:
                    raise RuntimeError(f"missing re-center owner in lane {lane}: {pos}")
                dest[slot] = root
                if pos in old_by_pos and root != old_by_pos[pos]:
                    self.stats["migrated_copies"] += 1
            self.stats["evicted_copies"] += len(old_by_pos.keys() - present)
        from litgpt.log_kv_cache import _upload

        self.owner_lo.copy_(_upload(owners, self.owner_lo.device))

    def read(self, cache, indices, keys, values, weights, valid):
        """Patch only affected rows in the materialized prefix, in FP32."""
        if not cache.alpha_count:
            return weights, valid
        b, g, slots = indices.shape
        width = cache.copy_pool_tokens
        owners = self.owner_lo.view(b * g, width)
        copy_lane, copy_slot = cache.alpha_valid.view_as(owners).nonzero(as_tuple=True)
        if not copy_lane.numel():
            return weights, valid
        if not slots:
            raise RuntimeError("re-center has live copies and no visible summaries")

        lo = cache.level_p_lo.flatten(2).gather(2, indices)
        sentinel = torch.iinfo(lo.dtype).max
        sorted_lo, order = lo.masked_fill(~valid, sentinel).view(b * g, slots).sort(dim=-1)
        hits = torch.searchsorted(sorted_lo, owners).clamp_max_(slots - 1)[copy_lane, copy_slot]
        target = owners[copy_lane, copy_slot]
        following = sorted_lo[copy_lane, (hits + 1).clamp_max(slots - 1)]
        bad = (target < 0) | (sorted_lo[copy_lane, hits] != target) | ((hits + 1 < slots) & (following == target))
        if bad.any():
            where = bad.nonzero()[0, 0]
            raise RuntimeError(f"re-center expected one summary for lane {int(copy_lane[where])}, "
                               f"copy slot {int(copy_slot[where])}, owner {int(target[where])}")
        packed = order[copy_lane, hits]

        # Stable reduction sums copies of one row in pool-slot order.
        dest, perm = (copy_lane * slots + packed).sort(stable=True)
        rows, counts = dest.unique_consecutive(return_counts=True)
        lane, slot = rows // slots, rows % slots
        batch, group = lane // g, lane % g
        physical = indices[batch, group, slot]
        mass = weights[batch, group, slot]
        remaining = mass - counts
        if (remaining < 0).any():
            raise RuntimeError("re-center found more live copies than summary members")
        copy_indices = (copy_lane[perm] * width + copy_slot[perm])
        for out, codes, scales, copies, copy_scales in (
                (keys, cache.level_k, cache.level_k_scale, cache.alpha_k_raw, cache.alpha_k_raw_scale),
                (values, cache.level_v, cache.level_v_scale, cache.alpha_v, cache.alpha_v_scale)):
            summary = decode(codes.flatten(2, 4)[batch, group, physical],
                             scales.flatten(2, 4)[batch, group, physical], torch.float32)
            exact = decode(copies.flatten(0, 1)[copy_indices],
                           copy_scales.flatten(0, 1)[copy_indices], torch.float32)
            removed = torch.segment_reduce(exact, "sum", lengths=counts)
            corrected = (mass[:, None] * summary - removed) / remaining.clamp_min(1)[:, None]
            out[batch, group, slot] = corrected.masked_fill(remaining[:, None] == 0, 0).to(out.dtype)
        weights[batch, group, slot] = remaining
        valid = valid & (weights > 0)
        self.stats[f"{self.phase}_reads"] += 1
        self.stats[f"{self.phase}_corrected_rows"] += rows.numel()
        return weights, valid
