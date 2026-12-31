"""Frozen attention replay for one KV group in Figure 5."""

import torch


def _attend(state, logits, values):
    peak, mass, weighted = state
    new_peak = torch.maximum(peak, logits.amax(-1, keepdim=True))
    rescale = (peak - new_peak).exp()
    weights = (logits - new_peak).exp()
    return new_peak, mass * rescale + weights.sum(-1, keepdim=True), weighted * rescale + weights @ values.float()


def _member_lse(previous, logits, index):
    # A slot can occur in multiple blocks and be absent from the current one.
    rows = index.expand_as(logits)
    peak = torch.full_like(previous, -torch.inf).scatter_reduce_(-1, rows, logits, reduce="amax")
    weights = (logits - peak.gather(-1, rows)).exp()
    mass = torch.zeros_like(previous).scatter_add_(-1, rows, weights)
    return torch.logaddexp(previous, peak + mass.log())


@torch.no_grad()
def group_errors(q, k, v, pos, exact_k, exact_v, semantic, shuffled, *, chunk=8192):
    """Return (masses, mean logit errors, squared residual sum, reference energy) per route.

    q [heads, tail, dim] and k [prefix + tail, dim] already include RoPE.
    Each route maps pos to its own local rows via (slot_k, slot_v, w, index).
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        heads, tail, dim = q.shape
        q = q.float()
        scale = dim**-0.5
        routes = semantic, shuffled
        lse = [q.new_full((heads, tail, w.numel()), -torch.inf) for _, _, w, _ in routes]

        # The first tail token is visible to every query, so all running peaks start finite.
        peak = q.new_full((heads, tail, 1), -torch.inf)
        common = peak, torch.zeros_like(peak), torch.zeros_like(q)
        time = torch.arange(tail, device=q.device)
        for start in range(0, tail, chunk):
            block = slice(start, start + chunk)
            logits = (q @ k[-tail:][block].float().T) * scale
            logits.masked_fill_(time[block] > time[:, None], -torch.inf)
            common = _attend(common, logits, v[-tail:][block])
        for start in range(0, len(exact_k), chunk):
            block = slice(start, start + chunk)
            common = _attend(common, (q @ exact_k[block].float().T) * scale, exact_v[block])

        reference = common
        for start in range(0, len(pos), chunk):
            block = slice(start, start + chunk)
            members = pos[block]
            logits = (q @ k.index_select(0, members).float().T) * scale
            reference = _attend(reference, logits, v.index_select(0, members))
            for i, (_, _, _, index) in enumerate(routes):
                lse[i] = _member_lse(lse[i], logits, index[block])
        output0 = reference[2] / reference[1]
        denominator = output0.square().sum().item()

        results = []
        for (slot_k, slot_v, w, _), target in zip(routes, lse):
            state = common
            errors = q.new_empty(w.shape)
            for start in range(0, len(w), chunk):
                block = slice(start, start + chunk)
                logits = (q @ slot_k[block].float().T) * scale + w[block].float().log()
                errors[block] = (target[..., block] - logits).abs().mean((0, 1))
                state = _attend(state, logits, slot_v[block])
            numerator = (state[2] / state[1] - output0).square().sum().item()
            results.append((w.cpu().numpy(), errors.cpu().numpy(), numerator, denominator))
        return tuple(results)
