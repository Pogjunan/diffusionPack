import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from diffusionpack.drifting.loss import drifting_loss


def pairwise_field(generated, positive, negative, negative_weight, temperatures):
    groups, count, dim = generated.shape
    reference = np.concatenate((generated, negative, positive), axis=1)
    weights = np.concatenate((
        np.ones((groups, count)), negative_weight,
        np.ones(positive.shape[:2]),
    ), axis=1)
    distance = np.sqrt(np.maximum(
        ((generated[:, :, None] - reference[:, None]) ** 2).sum(-1), 1e-8,
    ))
    scale = (distance * weights[:, None]).mean() / weights.mean()
    scale_input = max(scale / math.sqrt(dim), 1e-3)
    distance /= max(scale, 1e-3)
    distance[:, np.arange(count), np.arange(count)] += 100
    result = np.zeros_like(generated)
    split = count + negative.shape[1]
    for temperature in temperatures:
        logits = -distance / temperature
        row = np.exp(logits - logits.max(axis=-1, keepdims=True))
        row /= row.sum(axis=-1, keepdims=True)
        column = np.exp(logits - logits.max(axis=-2, keepdims=True))
        column /= column.sum(axis=-2, keepdims=True)
        affinity = np.sqrt(np.maximum(row * column, 1e-6)) * weights[:, None]
        force = np.zeros_like(generated)
        for group in range(groups):
            for sample in range(count):
                for pos in range(split, reference.shape[1]):
                    for neg in range(split):
                        force[group, sample] += (
                            affinity[group, sample, pos] * affinity[group, sample, neg]
                            * (reference[group, pos] - reference[group, neg]) / scale_input
                        )
        result += force / np.sqrt(max((force ** 2).mean(), 1e-8))
    return result, scale, scale_input


@pytest.mark.parametrize("negative_kind", ["none", "zero", "weighted"])
def test_loss_and_detached_gradient_against_pairwise_field(negative_kind):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(2, 3, 5))
    y = rng.normal(size=(2, 4, 5))
    negative_count = 0 if negative_kind == "none" else 2
    z = rng.normal(size=(2, negative_count, 5))
    w = rng.uniform(0.5, 3, size=(2, negative_count))
    if negative_kind == "zero":
        w.fill(0)
    temperatures = (0.02, 0.05, 0.2)
    field, scale, scale_input = pairwise_field(x, y, z, w, temperatures)
    generated = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    positive = torch.tensor(y, dtype=torch.float32, requires_grad=True)
    negative = torch.tensor(z, dtype=torch.float32, requires_grad=True)
    weight = torch.tensor(w, dtype=torch.float32, requires_grad=True)
    loss, info = drifting_loss(
        generated, positive, temperatures,
        negative=negative if negative_count else None,
        negative_weight=weight if negative_count else None,
        return_info=True,
    )
    loss.backward()
    np.testing.assert_allclose(loss.detach(), (field ** 2).mean(), rtol=3e-4)
    np.testing.assert_allclose(info["scale"], scale, rtol=3e-4)
    np.testing.assert_allclose(
        generated.grad, -2 * field / (generated.numel() * scale_input),
        rtol=5e-4, atol=5e-5,
    )
    assert positive.grad is None
    assert negative.grad is None
    assert weight.grad is None
    assert all(not value.requires_grad for value in info.values())


def test_loss_is_equivariant_to_samples_and_group_order():
    torch.manual_seed(91)
    x = torch.randn(3, 4, 6, requires_grad=True)
    y = torch.randn(3, 5, 6)
    z = torch.randn(3, 2, 6)
    w = torch.rand(3, 2) * 2
    loss = drifting_loss(x, y, negative=z, negative_weight=w)
    gradient = torch.autograd.grad(loss, x)[0]
    groups = torch.tensor([2, 0, 1])
    samples = torch.tensor([3, 1, 0, 2])
    permuted = x.detach()[groups][:, samples].requires_grad_()
    permuted_loss = drifting_loss(
        permuted, y[groups].flip(1), negative=z[groups].flip(1),
        negative_weight=w[groups].flip(1),
    )
    permuted_gradient = torch.autograd.grad(permuted_loss, permuted)[0]
    torch.testing.assert_close(permuted_loss, loss, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(
        permuted_gradient, gradient[groups][:, samples], rtol=1e-4, atol=2e-5,
    )


def test_zero_weight_negative_remains_in_softmax():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 5, 4)
    negative = x[:, :2].clone()
    without_negative = drifting_loss(x, y)
    zero_weight = drifting_loss(x, y, negative=negative, negative_weight=torch.zeros(2, 2))
    assert abs(float(without_negative - zero_weight)) > 1e-3


def test_empty_field_has_finite_zero_loss():
    x = torch.zeros(2, 3, 4, requires_grad=True)
    loss = drifting_loss(x, torch.zeros(2, 5, 4))
    loss.backward()
    assert loss.item() == 0
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


def test_field_calculations_remain_float32_under_autocast():
    torch.manual_seed(42)
    x = torch.randn(2, 3, 4, requires_grad=True)
    y = torch.randn(2, 5, 4, dtype=torch.float64)
    expected = drifting_loss(x, y)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = drifting_loss(x, y)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("temperature", [(), (0,), (-0.02,), (float("nan"),)])
def test_invalid_temperatures_raise(temperature):
    with pytest.raises(ValueError, match="Temperatures"):
        drifting_loss(torch.randn(2, 3, 4), torch.randn(2, 5, 4), temperature)


@pytest.mark.parametrize("case", ["rank", "group", "dim", "singleton", "empty", "negative", "weight"])
def test_invalid_shapes_raise(case):
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 5, 4)
    negative = None
    weight = None
    if case == "rank":
        x = x.flatten(1)
    elif case == "group":
        y = y[:1]
    elif case == "dim":
        y = y[:, :, :2]
    elif case == "singleton":
        x = x[:, :1]
    elif case == "empty":
        y = y[:, :0]
    elif case == "negative":
        negative = torch.randn(2, 3, 5)
    elif case == "weight":
        negative = torch.randn(2, 3, 4)
        weight = torch.ones(2, 4)
    with pytest.raises(ValueError):
        drifting_loss(x, y, negative=negative, negative_weight=weight)


@pytest.mark.parametrize("negative_kind", ["none", "zero", "weighted"])
def test_official_jax_loss_and_gradient(negative_kind):
    official = os.environ.get("DRIFTING_OFFICIAL_REPO")
    if not official:
        pytest.skip("Set DRIFTING_OFFICIAL_REPO to author commit 45ff033")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("einops")
    spec = importlib.util.spec_from_file_location("official_drift_loss", Path(official) / "drift_loss.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(131)
    generated = torch.randn(2, 4, 7, requires_grad=True)
    positive = torch.randn(2, 6, 7)
    negative = torch.randn(2, 3, 7) if negative_kind != "none" else None
    weight = None
    if negative_kind == "zero":
        weight = torch.zeros(2, 3)
    elif negative_kind == "weighted":
        weight = torch.rand(2, 3) * 3
    actual, actual_info = drifting_loss(
        generated, positive, negative=negative, negative_weight=weight, return_info=True,
    )
    actual_gradient = torch.autograd.grad(actual, generated)[0]
    x = jnp.asarray(generated.detach().numpy())
    y = jnp.asarray(positive.numpy())
    z = jnp.asarray(negative.numpy()) if negative is not None else None
    w = jnp.asarray(weight.numpy()) if weight is not None else None
    expected, expected_info = module.drift_loss(x, y, z, weight_neg=w)
    expected_gradient = jax.grad(
        lambda value: module.drift_loss(value, y, z, weight_neg=w)[0].mean()
    )(x)
    np.testing.assert_allclose(actual.detach(), np.asarray(expected).mean(), rtol=3e-5, atol=2e-5)
    np.testing.assert_allclose(actual_gradient, np.asarray(expected_gradient), rtol=3e-4, atol=2e-6)
    for name in expected_info:
        np.testing.assert_allclose(actual_info[name], np.asarray(expected_info[name]), rtol=3e-4, atol=2e-6)
