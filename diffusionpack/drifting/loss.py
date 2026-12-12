import math

import torch
from torch.nn import functional as F


def drifting_loss(generated, positive, temperatures=(0.02, 0.05, 0.2)):
    """Generated [groups, n_gen, dim]; positive [groups, n_pos, dim]."""
    groups, n_gen, dim = generated.shape
    if groups != positive.shape[0] or dim != positive.shape[2] or n_gen < 2:
        raise ValueError("Invalid generated and positive shapes")

    with torch.no_grad():
        old_gen = generated.detach().float()
        reference = torch.cat((old_gen, positive.detach().float()), dim=1)
        distance = torch.cdist(old_gen, reference).clamp_min(1e-4)
        scale = distance.mean().clamp_min(1e-3)
        scaled_gen = old_gen / (scale / math.sqrt(dim)).clamp_min(1e-3)
        scaled_ref = reference / (scale / math.sqrt(dim)).clamp_min(1e-3)
        normalized_distance = distance / scale
        self_mask = torch.eye(n_gen, device=generated.device)
        normalized_distance[:, :, :n_gen] += self_mask * 100

        drift = torch.zeros_like(scaled_gen)
        for temperature in temperatures:
            logits = -normalized_distance / temperature
            row = F.softmax(logits, dim=-1)
            column = F.softmax(logits, dim=-2)
            affinity = (row * column).clamp_min(1e-6).sqrt()
            neg, pos = affinity[:, :, :n_gen], affinity[:, :, n_gen:]
            neg_coeff = -neg * pos.sum(dim=-1, keepdim=True)
            pos_coeff = pos * neg.sum(dim=-1, keepdim=True)
            coeff = torch.cat((neg_coeff, pos_coeff), dim=-1)
            force = torch.bmm(coeff, scaled_ref)
            force = force - coeff.sum(dim=-1, keepdim=True) * scaled_gen
            drift += force / force.square().mean().clamp_min(1e-8).sqrt()
        target = scaled_gen + drift
        scale_input = (scale / math.sqrt(dim)).clamp_min(1e-3)

    return (generated.float() / scale_input - target).square().mean()
