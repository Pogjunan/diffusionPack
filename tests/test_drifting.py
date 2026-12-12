import torch

from diffusionpack.drifting.dit import DriftingDiT
from diffusionpack.drifting.loss import drifting_loss
from diffusionpack.drifting.mae import ResNetMAE


def test_drifting_gradient_and_shape():
    torch.manual_seed(1)
    generated = torch.randn(2, 3, 5, requires_grad=True)
    positive = torch.randn(2, 3, 5, requires_grad=True)
    loss = drifting_loss(generated, positive)
    loss.backward()
    assert torch.isfinite(loss)
    assert generated.grad is not None and torch.isfinite(generated.grad).all()
    assert positive.grad is None


def test_generator_and_frozen_encoder():
    model = DriftingDiT(resolution=8, classes=2, hidden_size=64, depth=1, heads=4)
    encoder = ResNetMAE(channels=8)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    noise = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 0, 1, 1])
    generated = model(noise, labels)
    assert generated.shape == noise.shape
    feat = encoder.features(generated)[-1]
    feat.sum().backward()
    assert model.final_linear.weight.grad is not None
    assert all(parameter.grad is None for parameter in encoder.parameters())
