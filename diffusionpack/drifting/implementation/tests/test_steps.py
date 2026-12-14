import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from diffusionpack.drifting.implementation.backbone import MLP
from diffusionpack.drifting.implementation.loss import basic_field, drifting_loss
from diffusionpack.drifting.implementation.dit import PatchEmbedding, patchify
from diffusionpack.drifting.implementation.toy import sample_real
from diffusionpack.drifting.previous.dit import DriftingDiT


def test_mlp_matches_previous_toy():
    torch.manual_seed(42)
    model = MLP()
    torch.manual_seed(42)
    old = nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    x = torch.randn(4, 32)
    assert model(x).shape == (4, 2)
    torch.testing.assert_close(model(x), old(x), rtol=0, atol=0)
    assert list(model.state_dict()) == list(old.state_dict())


def test_sample_real_shape():
    samples = sample_real(16, torch.device("cpu"), torch.Generator().manual_seed(42))
    assert samples.shape == (16, 2)
    assert torch.isfinite(samples).all()


def test_basic_field_value():
    x = torch.tensor([[0.0], [2.0], [4.0]])
    positive = torch.tensor([[1.0], [3.0]])
    V = basic_field(x, positive, 1 / math.log(2))
    torch.testing.assert_close(V[0], torch.tensor([-1.0]))


def test_basic_field_explicit_weighted_mean():
    torch.manual_seed(3)
    x, real = torch.randn(5, 3), torch.randn(7, 3)
    temperature = 0.5
    expected = []
    for i, point in enumerate(x):
        others = torch.cat((x[:i], x[i+1:]))
        kp = (-(real - point).norm(dim=1) / temperature).exp()
        kn = (-(others - point).norm(dim=1) / temperature).exp()
        expected.append((kp[:, None] * (real - point)).sum(0) / kp.sum()
                        - (kn[:, None] * (others - point)).sum(0) / kn.sum())
    torch.testing.assert_close(basic_field(x, real, temperature), torch.stack(expected), atol=1e-6, rtol=1e-5)


def test_frozen_target_gradient():
    x = torch.tensor([[0.0, 0.0], [2.0, 1.0], [4.0, -1.0]], requires_grad=True)
    real = torch.tensor([[1.0, 0.0], [3.0, 2.0]], requires_grad=True)
    V = basic_field(x.detach(), real.detach())
    loss = drifting_loss(x, real)
    loss.backward()
    torch.testing.assert_close(loss, V.square().mean())
    torch.testing.assert_close(x.grad, -2 * V / x.numel())
    assert real.grad is None


def test_single_optimizer_update():
    torch.manual_seed(42)
    model = MLP(4, 8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    epsilon = torch.randn(8, 4)
    before = model(epsilon).detach()
    x = model(epsilon)
    loss = drifting_loss(x, torch.randn(9, 2))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert not torch.equal(model(epsilon), before)


def test_patchify_legacy_order():
    x = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    expected = x.permute(0, 2, 3, 1).reshape(2, 16, 2, 16, 2, 3)
    expected = expected.permute(0, 1, 3, 2, 4, 5).reshape(2, 256, 12)
    torch.testing.assert_close(patchify(x, 2), expected, rtol=0, atol=0)
    torch.testing.assert_close(patchify(x, 2)[0, 0], x[0, :, :2, :2].permute(1, 2, 0).reshape(12), rtol=0, atol=0)


def test_patchify_rejects_bad_size():
    with pytest.raises(ValueError):
        patchify(torch.zeros(1, 3, 5, 4), 2)


def test_patch_embedding_matches_previous_given_weights():
    torch.manual_seed(42)
    old = DriftingDiT(hidden_size=48, depth=0, heads=4, patch_size=2)
    embedding = PatchEmbedding(hidden_size=48)
    embedding.patch_embed.load_state_dict(old.patch_embed.state_dict())
    x = torch.randn(2, 3, 32, 32)
    expected = x.permute(0, 2, 3, 1).reshape(2, 16, 2, 16, 2, 3)
    expected = old.patch_embed(expected.permute(0, 1, 3, 2, 4, 5).reshape(2, 256, 12))
    actual = embedding(x)
    assert actual.shape == (2, 256, 48)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    assert torch.isfinite(embedding.patch_embed.weight.grad).all()
    assert embedding.patch_embed.weight.grad.norm() > 0
