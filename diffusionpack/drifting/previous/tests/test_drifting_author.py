from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from diffusionpack.drifting.previous.config import DriftingConfig
from diffusionpack.drifting.previous.data import ReferenceBank, reference_images
from diffusionpack.drifting.previous.features import ConvNeXtFeatures, ConvNeXtGRN, FeatureModel, feature_groups
from diffusionpack.drifting.previous.loss import drifting_loss, ResNetMAE, image_loss
from diffusionpack.drifting.previous.main import run_drifting, sample_cfg
from diffusionpack.drifting.previous.evaluate import load_checkpoint


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_reference_bank():
    bank = ReferenceBank(2, 3)
    bank.add(torch.arange(7), torch.tensor([0, 1, 0, 0, 1, 0, 0]), torch.tensor([0, 0, 1, 1, 0, 0, 1], dtype=torch.bool))
    ids, flips = bank.sample(torch.tensor([0, 1, 0]), 3)
    assert set(ids[0].tolist()) == {3, 5, 6}
    assert set(ids[1].tolist()).issubset({1, 4})
    assert set(ids[2].tolist()) == {3, 5, 6}
    assert torch.equal(flips[0], ids[0] != 5)
    restored = ReferenceBank(2, 3)
    restored.load_state_dict(bank.state_dict())
    torch.manual_seed(10)
    a = bank.sample(torch.tensor([0, 1]), 5)
    torch.manual_seed(10)
    b = restored.sample(torch.tensor([0, 1]), 5)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    images = torch.arange(7 * 6).reshape(7, 1, 2, 3)
    restored = ReferenceBank(1, 2)
    restored.add(torch.tensor([0, 1]), torch.zeros(2, dtype=torch.long), torch.tensor([True, True]))
    result = reference_images(images, restored, torch.tensor([0]), 2, "cpu")
    assert set(result[:, 0, 0, 0].tolist()) == {2, 8}
    assert reference_images(images, restored, torch.tensor([0]), 0, "cpu").shape == (0, 1, 2, 3)


def test_group_order_and_cfg():
    x = torch.arange(2 * 3 * 4 * 5).reshape(6, 4, 5)
    grouped = feature_groups(x, 2, 3)
    for g in range(2):
        for location in range(4):
            assert torch.equal(grouped[g * 4 + location], x[g * 3:(g + 1) * 3, location])
    config = DriftingConfig(no_cfg_fraction=1.0)
    assert torch.equal(sample_cfg(config, 20, "cpu"), torch.ones(20))
    cfg = sample_cfg(replace(config, no_cfg_fraction=0.0), 500, "cpu")
    assert cfg.min() >= 1 and cfg.max() <= 4 and cfg.std() > 0


def test_grn_formula():
    torch.manual_seed(1)
    module = SimpleNamespace(weight=nn.Parameter(torch.randn(1, 1, 1, 3)), bias=nn.Parameter(torch.randn(1, 1, 1, 3)))
    x = torch.randn(2, 4, 4, 3, requires_grad=True)
    actual = ConvNeXtGRN(module)(x)
    norm = (x.square().sum((1, 2), keepdim=True) + 1e-6).sqrt()
    expected = module.weight * x * (norm / (norm.mean(-1, keepdim=True) + 1e-6)) + module.bias + x
    torch.testing.assert_close(actual, expected)


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Conv2d(3, 4, 16, stride=16)
        self.encoder = nn.Module()
        self.encoder.stages = nn.ModuleList([nn.Conv2d(4, 4, 1) for _ in range(4)])
        self.layernorm = nn.LayerNorm(4, eps=1e-6)


def test_frozen_feature_chunking():
    torch.manual_seed(4)
    mae = ResNetMAE(4, (1, 1, 1, 1), 1, 2)
    convnext = ConvNeXtFeatures(backbone=FakeBackbone())
    full = FeatureModel(mae, convnext, 4, False)
    chunked = FeatureModel(mae, convnext, 2, True)
    x = torch.randn(4, 3, 16, 16).mul(0.3).requires_grad_()
    y = x.detach().clone().requires_grad_()
    a, b = full.activations(x), chunked.activations(y)
    assert len([key for key in a if key.startswith("convenxt_")]) == 11
    assert set(a) == set(b)
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=2e-5)
    sum(v.square().mean() for v in a.values()).backward()
    sum(v.square().mean() for v in b.values()).backward()
    torch.testing.assert_close(x.grad, y.grad, atol=2e-5, rtol=2e-4)
    assert x.grad.abs().max() > 0
    assert all(p.grad is None for p in chunked.parameters())


def test_drifting_weighted_gradient():
    torch.manual_seed(7)
    x = torch.randn(3, 4, 7, requires_grad=True)
    y = torch.randn(3, 5, 7, requires_grad=True)
    z = torch.randn(3, 2, 7, requires_grad=True)
    weights = torch.tensor([[0., 0.], [2., 2.], [3., 3.]])
    value, info = drifting_loss(x, y, negative=z, negative_weight=weights, return_info=True)
    value.backward()
    assert value.isfinite() and x.grad.isfinite().all()
    assert y.grad is None and z.grad is None
    assert info["scale"] > 0


def test_cpu_pipeline(tmp_path):
    root = tmp_path / "images"
    for split in ("train", "val"):
        for label in ("a", "b"):
            path = root / split / label
            path.mkdir(parents=True)
            for i in range(4):
                im = torch.randint(256, (16, 16, 3), generator=torch.Generator().manual_seed(i + 10 * (label == "b") + 100 * (split == "val")), dtype=torch.uint8)
                Image.fromarray(im.numpy()).save(path / f"{i}.png")
    cfg = DriftingConfig(dataset="folder", data_root=str(root), resolution=16, device="cpu", use_convnext=False,
                         hidden_size=32, depth=1, heads=4, patch_size=4, mae_channels=4, mae_layers=(1, 1, 1, 1),
                         mae_steps=2, mae_finetune_steps=0, mae_batch_size=4, mae_warmup_steps=0,
                         class_groups=2, samples_per_class=2, positive_per_class=3, negative_per_class=2,
                         reference_batch_size=4, positive_bank_size=3, negative_bank_size=5,
                         feature_batch_size=3, feature_checkpoint=True, statistics=True,
                         train_steps=2, warmup_steps=0, save_every=1, log_every=1,
                         output=str(tmp_path / "resume"), mae_output=str(tmp_path / "mae"), sample_count=4, sample_batch_size=2)
    run_drifting(cfg, "pretrain")
    validation = run_drifting(cfg, "mae-check")
    assert validation["count"] == 8
    assert 0 <= validation["unmasked_classifier_accuracy"] <= 1
    assert validation["masked_rgb_mse"] >= 0
    run_drifting(cfg, "train")
    resumed = run_drifting(replace(cfg, train_steps=4), "train")
    continuous = run_drifting(replace(cfg, train_steps=4, output=str(tmp_path / "continuous")), "train")
    a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in (resumed, continuous))
    for key in ("model", "ema"):
        for name in a[key]:
            assert torch.equal(a[key][name], b[key][name]), name
    assert a["references"]["cursor"] == b["references"]["cursor"]
    for name in ("positive", "negative"):
        for key in a["references"][name]:
            assert torch.equal(a["references"][name][key], b["references"][name][key])
    result = run_drifting(replace(cfg, train_steps=4), "inference")
    assert result["count"] == 4 and result["nfe"] == 1
    assert len(list(Path(result["samples_dir"]).glob("*.png"))) == 4
    assert result["raw_rms"] >= 0
    assert json.loads((Path(cfg.output) / "inference_ema.json").read_text())["weights"] == "ema"


def test_chunked_joint_loss_gradient():
    torch.manual_seed(7)
    mae = ResNetMAE(4, (1, 1, 1, 1), 1, 2)
    convnext = ConvNeXtFeatures(backbone=FakeBackbone())
    full = FeatureModel(mae, convnext, 16, False)
    chunked = FeatureModel(mae, convnext, 2, True)
    x = (torch.randn(4, 3, 16, 16) * 0.3).requires_grad_()
    y = x.detach().clone().requires_grad_()
    pos = torch.randn(6, 3, 16, 16).clamp(-1, 1)
    neg = torch.randn(4, 3, 16, 16).clamp(-1, 1)
    cfg = torch.tensor([1., 2.])
    config = DriftingConfig(statistics=True)
    a, _ = image_loss(full, x, pos, neg, cfg, config)
    b, _ = image_loss(chunked, y, pos, neg, cfg, config)
    a.backward()
    b.backward()
    torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(x.grad, y.grad, atol=5e-4, rtol=5e-4)
    assert all(p.grad is None for p in chunked.parameters())


def test_legacy_checkpoint_loading(tmp_path):
    path = tmp_path / "v2.pt"
    torch.save({"format_version": 2, "stage": "pretrain"}, path)
    assert load_checkpoint(path, "pretrain")["format_version"] == 2
    with pytest.raises(ValueError):
        load_checkpoint(path, "train")


def test_convnext_training_input_is_not_clipped():
    encoder = ConvNeXtFeatures(backbone=FakeBackbone())
    x = torch.full((2, 3, 8, 8), 2.0, requires_grad=True)
    received = []
    handle = encoder.backbone.embeddings.register_forward_pre_hook(lambda module, args: received.append(args[0]))
    encoder(x)
    handle.remove()
    expected = ((x + 1) / 2 - encoder.mean) / encoder.std
    torch.testing.assert_close(received[0][:, :, 0, 0], expected[:, :, 0, 0])
    grad, = torch.autograd.grad(received[0].sum(), x)
    assert grad.abs().min() > 0
