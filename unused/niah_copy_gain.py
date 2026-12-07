"""Readout gain of one unit-mass copy next to the unchanged, committed summaries."""

import torch

from litgpt.beta_log_kv import _group_inputs


def beta_copy_gains(block, parents, layout):
    """D(X,S) - D(X,S+i) for each input i, using both parents of a four-row cut."""
    idx, _, w = _group_inputs(block, layout)
    second = layout[:, 1] == 4
    first = layout[:, 2]
    parent = torch.stack((first, first + second.long()), dim=1)
    wp = parents[2][parent].double()
    wp[:, 1] *= second
    w = w.double()
    x = torch.cat((w, torch.zeros_like(wp)), dim=1)
    s = torch.cat((torch.zeros_like(w), wp), dim=1)
    px = x / x.sum(-1, keepdim=True)
    # Cases: only the summaries, then the summaries plus each candidate in turn.
    copies = torch.eye(s.size(1), device=s.device, dtype=s.dtype)[:w.size(1)]
    cases = torch.cat((s[:, None], s[:, None] + copies), dim=1)
    pr = cases / cases.sum(-1, keepdim=True)
    k, v = (torch.cat((raw[idx], reduced[parent]), dim=1).double()
            for raw, reduced in zip(block[:2], parents[:2]))
    energy = (px * v.square().sum(-1)).sum(-1).clamp_min(1e-12)
    k = k - (px[:, None] @ k)
    v = v - (px[:, None] @ v)
    mean_error = ((px[:, None] - pr) @ v).square().sum(-1)

    # Cov(p) = V.T @ (diag(p) - p p.T) @ K. Evaluate its squared Frobenius
    # difference with at most 6x6 Gram matrices instead of head_dim x head_dim.
    def center(p):
        return torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)

    delta = center(px)[:, None] - center(pr)
    gram_v = (v @ v.transpose(-1, -2))[:, None]
    gram_k = (k @ k.transpose(-1, -2))[:, None]
    cov_error = (delta * (gram_v @ delta @ gram_k)).sum(dim=(-2, -1))
    error = (mean_error + cov_error / k.size(-1)) / energy[:, None]
    gain = error[:, :1] - error[:, 1:]
    # Only an isolated two-singleton tail is symmetric; its four-row counterpart
    # can have a different gain for each child because the other parent survives.
    tie = ~second & (w[:, 0] == 1) & (w[:, 1] == 1)
    gain[:, 1] = torch.where(tie, gain[:, 0], gain[:, 1])
    return gain


def tier_copy_gains(children, distortion, key_mse):
    """Closed form for a two-row merge; key_mse = ||k_a-k_b||² / d_k."""
    total = sum(child[0] for child in children)
    a, b = (child[0] / total for child in children)
    gains = []
    for other, (_, v_residual) in zip((b, a), distortion):
        # The added covariance is t * (v_a-v_b)(k_a-k_b). The existing
        # normalized V residual already includes other² / input V energy.
        t = total * (other / (total + 1)) ** 2
        gains.append(v_residual * (key_mse * total * (2 * a * b - t) - 1) / (total + 1) ** 2)
    return gains
