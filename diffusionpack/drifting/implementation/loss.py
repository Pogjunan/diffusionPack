import torch
from torch.nn import functional as F


def basic_field(generated, positive, temperature=0.05):
    logits_pos = -torch.cdist(generated, positive) / temperature
    logits_neg = -torch.cdist(generated, generated) / temperature
    logits_neg.fill_diagonal_(float("-inf"))
    A_pos = logits_pos.softmax(dim=1)
    A_neg = logits_neg.softmax(dim=1)
    V_pos = A_pos @ positive - generated
    V_neg = A_neg @ generated - generated
    return V_pos - V_neg


def drifting_loss(generated, positive, temperature=0.05):
    with torch.no_grad():
        V = basic_field(generated, positive, temperature)
        target = generated + V
    return F.mse_loss(generated, target)
