import importlib.util
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from diffusionpack.drifting.dit import DriftingDiT, RMSNorm


def test_patch_coordinates_and_unpatchify():
    model = DriftingDiT(4, 2, 12, 0, 3, 2)
    model.norm_out = nn.Identity()
    with torch.no_grad():
        model.position.zero_()
        model.patch_embed.weight.copy_(torch.eye(12))
        model.final_linear.weight.copy_(torch.eye(12))
    seen = []
    handle = model.patch_embed.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    noise = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    generated = model(noise, torch.tensor([1]), torch.zeros(1, 32, dtype=torch.long))
    handle.remove()
    expected = torch.tensor([[
        [0, 16, 32, 1, 17, 33, 4, 20, 36, 5, 21, 37],
        [2, 18, 34, 3, 19, 35, 6, 22, 38, 7, 23, 39],
        [8, 24, 40, 9, 25, 41, 12, 28, 44, 13, 29, 45],
        [10, 26, 42, 11, 27, 43, 14, 30, 46, 15, 31, 47],
    ]], dtype=torch.float32)
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(generated, noise, rtol=0, atol=0)


def test_zero_initialization_and_first_gradient():
    torch.manual_seed(22)
    model = DriftingDiT(8, 3, 64, 1, 4, 2)
    assert model.position.requires_grad
    assert model.blocks[0].mlp_gate.out_features == 192
    assert model.norm_out.weight.shape == (64,)
    assert model.blocks[0].norm1.eps == 1e-6
    assert 0.015 < model.class_embed.weight.std().item() < 0.025
    assert torch.count_nonzero(model.final_modulation[-1].weight) == 0
    assert torch.count_nonzero(model.blocks[0].modulation[-1].weight) == 0
    noise = torch.randn(2, 3, 8, 8)
    output = model(noise, torch.tensor([0, 2]), torch.zeros(2, 32, dtype=torch.long))
    assert output.shape == noise.shape
    assert torch.count_nonzero(output) == 0
    (output - noise).square().mean().backward()
    assert model.final_linear.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.final_linear.weight.grad).all()


def test_explicit_conditioning_is_deterministic():
    torch.manual_seed(73)
    model = DriftingDiT(8, 3, 32, 1, 4, 2).eval()
    with torch.no_grad():
        nn.init.normal_(model.final_linear.weight, std=0.1)
        nn.init.normal_(model.final_modulation[-1].weight, std=0.1)
        nn.init.normal_(model.blocks[0].modulation[-1].weight, std=0.1)
    noise = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    style = torch.zeros(2, 32, dtype=torch.long)
    output = model(noise, labels, style)
    assert torch.equal(output, model(noise, labels, style, cfg_scale=1.0))
    assert torch.equal(output, model(noise, labels, style, cfg_scale=torch.ones(2)))
    assert not torch.allclose(output, model(noise, labels + 1, style))
    assert not torch.allclose(output, model(noise, labels, style + 1))
    assert not torch.allclose(output, model(noise, labels, style, cfg_scale=3.0))
    output.square().mean().backward()
    for parameter in (model.class_embed.weight, model.style_embed,
                      model.cfg_embedder[0].weight, model.register_projection.weight,
                      model.position, model.blocks[0].qkv.weight):
        assert parameter.grad.abs().sum() > 0
        assert torch.isfinite(parameter.grad).all()


def test_rmsnorm_statistics_stay_finite_in_low_precision():
    norm = RMSNorm(4)
    x = torch.tensor([[10000, 10000, -10000, -10000]], dtype=torch.float16)
    output = norm(x)
    assert output.dtype == x.dtype
    torch.testing.assert_close(output, torch.tensor([[1, 1, -1, -1]], dtype=x.dtype))


def test_official_generator_forward_and_gradient(monkeypatch):
    official = os.environ.get("DRIFTING_OFFICIAL_REPO")
    if not official:
        pytest.skip("Set DRIFTING_OFFICIAL_REPO to author commit 45ff033")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    traverse = pytest.importorskip("flax.traverse_util")
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(official)
    spec = importlib.util.spec_from_file_location("official_generator", Path(official) / "models/generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.DitGen(
        cond_dim=32, num_classes=3, noise_classes=64, noise_coords=32,
        input_size=8, in_channels=3, n_cls_tokens=16, patch_size=2,
        hidden_size=32, depth=1, num_heads=4, out_channels=3,
        use_qknorm=True, use_swiglu=True, use_rope=True, use_rmsnorm=True,
    )

    def reference_forward(model, noise, labels, style, cfg):
        condition = model.c_cfg_noise_to_cond(labels, cfg, style)
        return model.generate_image(noise, condition)

    torch.manual_seed(19)
    model = DriftingDiT(8, 3, 32, 1, 4, 2)
    with torch.no_grad():
        for layer in (model.final_linear, model.final_modulation[-1], model.blocks[0].modulation[-1]):
            nn.init.normal_(layer.weight, std=0.1)
            nn.init.normal_(layer.bias, std=0.03)
    noise = torch.randn(2, 3, 8, 8, requires_grad=True)
    labels = torch.tensor([1, 2])
    style = torch.randint(64, (2, 32))
    cfg = torch.tensor([0.7, 2.3])
    x_jax = jnp.asarray(noise.detach().permute(0, 2, 3, 1).numpy())
    args = (jnp.asarray(labels.numpy()), jnp.asarray(style.numpy()), jnp.asarray(cfg.numpy()))
    params = reference.init(jax.random.PRNGKey(4), x_jax, *args, method=reference_forward)["params"]
    flat = traverse.flatten_dict(params, sep="/")
    torch.testing.assert_close(model.position, torch.tensor(np.asarray(flat["LightningDiT_0/pos_embed"]).copy()))
    values = model.state_dict()
    mapping = {
        "Embed_0/embedding": "class_embed.weight",
        "RMSNorm_0/weight": "cfg_norm.weight",
        "LightningDiT_0/pos_embed": "position",
        "LightningDiT_0/cls_embed": "register_tokens",
        "LightningDiT_0/blocks_0/RMSNorm_0/weight": "blocks.0.norm1.weight",
        "LightningDiT_0/blocks_0/RMSNorm_1/weight": "blocks.0.norm2.weight",
        "LightningDiT_0/blocks_0/Attention_0/q_norm/weight": "blocks.0.q_norm.weight",
        "LightningDiT_0/blocks_0/Attention_0/k_norm/weight": "blocks.0.k_norm.weight",
        "LightningDiT_0/FinalLayer_0/RMSNorm_0/weight": "norm_out.weight",
    }
    linear = {
        "TimestepEmbedder_0/TorchLinear_0": "cfg_embedder.0",
        "TimestepEmbedder_0/TorchLinear_1": "cfg_embedder.2",
        "LightningDiT_0/TorchLinear_0": "patch_embed",
        "LightningDiT_0/TorchLinear_1": "register_projection",
        "LightningDiT_0/blocks_0/TorchLinear_0": "blocks.0.modulation.1",
        "LightningDiT_0/blocks_0/Attention_0/TorchLinear_0": "blocks.0.qkv",
        "LightningDiT_0/blocks_0/Attention_0/TorchLinear_1": "blocks.0.attn_out",
        "LightningDiT_0/blocks_0/SwiGLUFFN_0/TorchLinear_0": "blocks.0.mlp_gate",
        "LightningDiT_0/blocks_0/SwiGLUFFN_0/TorchLinear_1": "blocks.0.mlp_value",
        "LightningDiT_0/blocks_0/SwiGLUFFN_0/TorchLinear_2": "blocks.0.mlp_out",
        "LightningDiT_0/FinalLayer_0/TorchLinear_0": "final_modulation.1",
        "LightningDiT_0/FinalLayer_0/TorchLinear_1": "final_linear",
    }
    for flax_name, torch_name in linear.items():
        mapping[flax_name + "/Dense_0/kernel"] = torch_name + ".weight"
        mapping[flax_name + "/Dense_0/bias"] = torch_name + ".bias"
    assert set(flat) == set(mapping) | {f"noise_embeds_{i}/embedding" for i in range(32)}
    for flax_name, torch_name in mapping.items():
        value = values[torch_name].numpy()
        flat[flax_name] = jnp.asarray(value.T if flax_name.endswith("/kernel") else value)
    for i in range(32):
        flat[f"noise_embeds_{i}/embedding"] = jnp.asarray(values["style_embed"][i].numpy())
    params = traverse.unflatten_dict(flat, sep="/")
    expected = reference.apply({"params": params}, x_jax, *args, method=reference_forward)
    actual = model(noise, labels, style, cfg)
    expected = torch.tensor(np.asarray(expected).copy()).permute(0, 3, 1, 2)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
    actual.square().mean().backward()
    gradient = jax.grad(lambda x: jnp.mean(reference.apply(
        {"params": params}, x, *args, method=reference_forward) ** 2))(x_jax)
    gradient = torch.tensor(np.asarray(gradient).copy()).permute(0, 3, 1, 2)
    torch.testing.assert_close(noise.grad, gradient, atol=2e-7, rtol=2e-4)
