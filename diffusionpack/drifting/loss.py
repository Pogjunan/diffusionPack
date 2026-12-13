import math

import torch
from torch.nn import functional as F


def drifting_loss(
    generated,
    positive,
    temperatures=(0.02, 0.05, 0.2),
    negative=None,
    negative_weight=None,
    return_info=False,
):
    """Features: [groups, samples, dim]; negative weights: [groups, samples]."""
    if generated.ndim != 3 or positive.ndim != 3:
        raise ValueError("Features must have shape [groups, samples, dim]")
    groups, n_gen, dim = generated.shape
    if (
        groups == 0 or dim == 0 or n_gen < 2 or positive.shape[1] == 0
        or groups != positive.shape[0] or dim != positive.shape[2]
    ):
        raise ValueError("Invalid generated and positive shapes")
    if not temperatures or any(t <= 0 or not math.isfinite(t) for t in temperatures):
        raise ValueError("Temperatures must be finite and positive")
    if negative is None:
        if negative_weight is not None:
            raise ValueError("negative_weight requires negative features")
        negative = positive[:, :0]
    if negative.ndim != 3 or negative.shape[0] != groups or negative.shape[2] != dim:
        raise ValueError("Invalid negative feature shape")
    if negative_weight is not None and negative_weight.shape != negative.shape[:2]:
        raise ValueError("negative_weight must have shape [groups, negative samples]")

    with torch.no_grad(), torch.autocast(device_type=generated.device.type, enabled=False):
        old_gen = generated.detach().float()
        reference = torch.cat((old_gen, negative.detach().float(), positive.detach().float()), dim=1)
        if negative_weight is None:
            negative_weight = torch.ones_like(negative[:, :, 0])
        weight = torch.cat((
            torch.ones_like(old_gen[:, :, 0]),
            negative_weight.detach().float(),
            torch.ones_like(positive[:, :, 0], dtype=torch.float32),
        ), dim=1)
        distance_squared = (
            old_gen.square().sum(dim=-1, keepdim=True)
            + reference.square().sum(dim=-1).unsqueeze(1)
            - 2 * torch.bmm(old_gen, reference.transpose(1, 2))
        )
        distance = distance_squared.clamp_min(1e-8).sqrt()
        scale = (distance * weight[:, None, :]).mean() / weight.mean()
        scale_input = (scale / math.sqrt(dim)).clamp_min(1e-3)
        scaled_gen = old_gen / scale_input
        scaled_ref = reference / scale_input
        normalized_distance = distance / scale.clamp_min(1e-3)
        self_mask = torch.eye(n_gen, device=generated.device)
        normalized_distance[:, :, :n_gen] += self_mask * 100

        drift = torch.zeros_like(scaled_gen)
        info = {"scale": scale, "scale_input": scale_input}
        n_neg = n_gen + negative.shape[1]
        for temperature in temperatures:
            logits = -normalized_distance / temperature
            row = F.softmax(logits, dim=-1)
            column = F.softmax(logits, dim=-2)
            affinity = (row * column).clamp_min(1e-6).sqrt()
            affinity = affinity * weight[:, None, :]
            neg, pos = affinity[:, :, :n_neg], affinity[:, :, n_neg:]
            neg_coeff = -neg * pos.sum(dim=-1, keepdim=True)
            pos_coeff = pos * neg.sum(dim=-1, keepdim=True)
            coeff = torch.cat((neg_coeff, pos_coeff), dim=-1)
            force = torch.bmm(coeff, scaled_ref)
            force = force - coeff.sum(dim=-1, keepdim=True) * scaled_gen
            force_squared = force.square().mean()
            info[f"loss_{temperature}"] = force_squared
            drift += force / force_squared.clamp_min(1e-8).sqrt()
        target = scaled_gen + drift
        info["drift_rms"] = drift.square().mean().sqrt()

    loss = (generated.float() / scale_input - target).square().mean()
    return (loss, info) if return_info else loss
