import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

from diffusionpack.drifting.features import feature_groups
from diffusionpack.drifting.mae import ResNetMAE, patch_input, unpatch_input


@pytest.mark.parametrize("patch_size", [1, 2, 4])
def test_mae_patch_coordinates(patch_size):
    image = torch.arange(3 * 8 * 8).reshape(1, 3, 8, 8).float()
    patches = patch_input(image, patch_size)
    for row in range(patch_size):
        for column in range(patch_size):
            for channel in range(3):
                index = (row * patch_size + column) * 3 + channel
                torch.testing.assert_close(
                    patches[0, index], image[0, channel, row::patch_size, column::patch_size]
                )
    torch.testing.assert_close(unpatch_input(patches, patch_size), image)


def test_feature_groups_preserve_class_sample_location():
    features = torch.arange(2 * 3 * 5 * 7).reshape(2 * 3, 5, 7)
    groups = feature_groups(features, class_groups=2, samples_per_class=3)
    for label in range(2):
        for location in range(5):
            for sample in range(3):
                torch.testing.assert_close(
                    groups[label * 5 + location, sample], features[label * 3 + sample, location]
                )
    with pytest.raises(ValueError, match="Features"):
        feature_groups(features, class_groups=3, samples_per_class=3)


def test_mae_reconstruction_classifier_and_shapes():
    model = ResNetMAE(channels=8, layers=(2, 2, 2, 2), input_patch_size=2, classes=3)
    images = torch.randn(2, 3, 32, 32)
    reconstruction, logits = model(images, return_logits=True)
    assert reconstruction.shape == images.shape
    assert logits.shape == (2, 3)
    features = model.activations(images)
    assert features["global"].shape == (2, 1, 3 * 32 * 32)
    assert features["norm_x"].shape == (2, 1, 12)
    assert features["conv1"].shape == (2, 16 * 16, 8)
    assert features["layer4"].shape == (2, 2 * 2, 64)
    assert features["layer4_blk2"].shape == (2, 2 * 2, 64)
    assert features["conv1_mean_4"].shape == (2, 4 * 4, 8)
    assert features["layer4_std_2"].shape == (2, 1, 64)
    assert "layer4_std_4" not in features
    torch.testing.assert_close(features["global"], images.permute(0, 2, 3, 1).reshape(2, 1, -1))


def test_feature_statistics_use_population_variance_and_spatial_patches():
    model = ResNetMAE(channels=8, layers=(1, 1, 1, 1))
    images = torch.randn(2, 3, 16, 16)
    features = model.activations(images)
    locations = features["conv1"].reshape(2, 16, 16, 8)
    expected_mean = locations.mean(dim=(1, 2)).unsqueeze(1)
    expected_std = (locations.var(dim=(1, 2), correction=0) + 1e-6).sqrt().unsqueeze(1)
    torch.testing.assert_close(features["conv1_mean"], expected_mean)
    torch.testing.assert_close(features["conv1_std"], expected_std)
    for row in range(4):
        for column in range(4):
            patch = locations[:, row * 4:(row + 1) * 4, column * 4:(column + 1) * 4]
            torch.testing.assert_close(features["conv1_mean_4"][:, row * 4 + column], patch.mean(dim=(1, 2)))
            torch.testing.assert_close(
                features["conv1_std_4"][:, row * 4 + column],
                (patch.var(dim=(1, 2), correction=0) + 1e-6).sqrt(),
            )


def test_frozen_mae_keeps_input_gradient():
    torch.manual_seed(9)
    model = ResNetMAE(channels=8, layers=(2, 2, 2, 2)).eval().requires_grad_(False)
    images = torch.randn(2, 3, 16, 16, requires_grad=True)
    features = model.activations(images)
    objective = sum((value * torch.randn_like(value)).mean() for value in features.values())
    objective.backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()
    assert images.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_patched_mask_loss_matches_original_pixels():
    images = torch.randn(2, 3, 16, 16)
    reconstruction = torch.randn_like(images)
    patch_size = 2
    mask = (torch.rand(2, 1, 4, 4) < 0.5).float().repeat_interleave(2, 2).repeat_interleave(2, 3)
    mask[:, :, 0, 0] = 1
    patched_error = (patch_input(reconstruction, patch_size) - patch_input(images, patch_size)).square()
    official_loss = (patched_error * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3))
    original_mask = mask.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)
    original_loss = ((reconstruction - images).square() * original_mask).sum(dim=(1, 2, 3))
    original_loss = original_loss * patch_size ** 2 / original_mask.sum(dim=(1, 2, 3))
    torch.testing.assert_close(original_loss, official_loss)


def test_official_mae_forward_and_input_gradient(monkeypatch):
    official = os.environ.get("DRIFTING_OFFICIAL_REPO")
    if not official:
        pytest.skip("Set DRIFTING_OFFICIAL_REPO to author commit 45ff033")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    traverse = pytest.importorskip("flax.traverse_util")
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(official)
    spec = importlib.util.spec_from_file_location("official_mae", Path(official) / "models/mae_model.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "official_mae", module)
    spec.loader.exec_module(module)
    reference = module.MAEResNetJAX(
        num_classes=3, base_channels=32, layers=(2, 2, 2, 2), input_patch_size=2,
    )

    def reference_forward(model, images):
        maps = model.encoder(module.patch_input(images, model.input_patch_size), train=False)
        return model.decoder(maps), model.fc(maps["layer4"].mean(axis=(1, 2)))

    torch.manual_seed(12)
    model = ResNetMAE(channels=32, layers=(2, 2, 2, 2), input_patch_size=2, classes=3)
    model.eval().requires_grad_(False)
    images = torch.randn(2, 3, 32, 32, requires_grad=True)
    x_jax = jnp.asarray(images.detach().permute(0, 2, 3, 1).numpy())
    params = reference.init(jax.random.PRNGKey(0), x_jax, method=reference_forward)["params"]
    flat = traverse.flatten_dict(params)
    converted = {}
    for name, tensor in model.state_dict().items():
        parts = name.split(".")
        names, parameter = parts[:-1], parts[-1]
        if names[0] == "stem":
            key = ("encoder", "conv1" if names[1] == "0" else "gn1")
        elif names[0] == "stages":
            key = ("encoder", f"stages_{names[1]}", f"layers_{names[2]}")
            if names[3] == "shortcut":
                key += ("proj_conv" if names[4] == "0" else "proj_gn",)
            else:
                key += (names[3].replace("norm", "gn"),)
        elif names[0] == "stage_norms":
            key = ("encoder", f"layer{int(names[1]) + 1}_norm")
        elif names[0] == "bridge":
            key = ("decoder", "bridge", "conv" if names[1] == "0" else "gn")
        elif names[0].startswith("up"):
            key = ("decoder", names[0])
            if names[1] == "concat_norm":
                key += ("concat_norm_fn",)
            else:
                key += (names[1], "conv" if names[2] == "0" else "gn")
        elif names[0] == "output":
            key = ("decoder", "head")
        elif names[0] == "classifier":
            key = ("fc",)
        else:
            raise AssertionError(name)
        value = tensor.numpy()
        if parameter == "weight" and value.ndim == 4:
            value, kind = value.transpose(2, 3, 1, 0), "kernel"
        elif parameter == "weight" and value.ndim == 2:
            value, kind = value.T, "kernel"
        else:
            kind = "scale" if parameter == "weight" else "bias"
        key += (kind,)
        assert flat[key].shape == value.shape
        converted[key] = jnp.asarray(value)
    assert set(converted) == set(flat)
    params = {"params": traverse.unflatten_dict(converted)}

    expected_reconstruction, expected_logits = reference.apply(params, x_jax, method=reference_forward)
    reconstruction, logits = model(images, return_logits=True)
    np.testing.assert_allclose(
        patch_input(reconstruction, 2).detach().permute(0, 2, 3, 1).numpy(),
        np.asarray(expected_reconstruction), atol=5e-5, rtol=1e-4,
    )
    np.testing.assert_allclose(logits.detach().numpy(), np.asarray(expected_logits), atol=2e-5, rtol=1e-4)
    expected_features = reference.apply(params, x_jax, method=reference.get_activations)
    features = model.activations(images)
    assert set(features) == set(expected_features) | {"global"}
    for name, value in expected_features.items():
        np.testing.assert_allclose(
            features[name].detach().numpy(), np.asarray(value), atol=5e-5, rtol=1e-4, err_msg=name,
        )

    coefficients = {name: torch.randn_like(features[name]) for name in ("conv1", "layer2_std", "norm_x")}
    objective = sum((features[name] * value).mean() for name, value in coefficients.items())
    objective.backward()

    def reference_objective(x):
        values = reference.apply(params, x, method=reference.get_activations)
        return sum(jnp.mean(values[name] * jnp.asarray(weight.numpy())) for name, weight in coefficients.items())

    gradient = jax.grad(reference_objective)(x_jax)
    gradient = torch.tensor(np.asarray(gradient).copy()).permute(0, 3, 1, 2)
    torch.testing.assert_close(images.grad, gradient, atol=2e-7, rtol=3e-4)
