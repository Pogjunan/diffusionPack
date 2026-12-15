from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from diffusionpack.drifting.config import DriftingConfig
from diffusionpack.drifting.data import load_dataset
from diffusionpack.drifting.loss import drifting_loss
from diffusionpack.drifting.runner import image_loss, load_checkpoint, run_drifting


class TinyFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1)

    def activations(self, images, statistics=True):
        features = self.conv(images)
        return {"global": images.flatten(1).unsqueeze(1),
                "locations": features.flatten(2).transpose(1, 2)}


def test_image_loss_grouping_cfg_and_input_gradient():
    torch.manual_seed(4)
    mae = TinyFeatures().eval().requires_grad_(False)
    generated = torch.randn(6, 3, 2, 2, requires_grad=True)
    positive = torch.randn(10, 3, 2, 2, requires_grad=True)
    negative = torch.randn(4, 3, 2, 2, requires_grad=True)
    cfg = torch.tensor([1.0, 2.5])
    config = DriftingConfig()
    actual, _ = image_loss(mae, generated, positive, negative, cfg, config)
    expected = generated.new_zeros(())
    all_features = [mae.activations(value) for value in (generated, positive, negative)]
    for name in all_features[0]:
        groups = []
        for feature, n in zip(all_features, (3, 5, 2)):
            value = feature[name]
            groups.append(torch.stack([value[label * n:(label + 1) * n, location]
                                       for label in range(2) for location in range(value.shape[1])]))
        weight = torch.stack([torch.full((2,), float((cfg[label] - 1) * 2 / 2))
                              for label in range(2) for _ in range(all_features[0][name].shape[1])])
        expected = expected + drifting_loss(groups[0], groups[1], config.temperatures, groups[2], weight)
    torch.testing.assert_close(actual, expected)
    actual_grad, = torch.autograd.grad(actual, generated, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, generated)
    torch.testing.assert_close(actual_grad, expected_grad)
    actual.backward()
    assert generated.grad.abs().sum() > 0
    assert positive.grad is None and negative.grad is None
    assert all(parameter.grad is None for parameter in mae.parameters())


@pytest.fixture
def tiny_config(tmp_path):
    random = np.random.default_rng(9)
    for split, count in (("train", 4), ("val", 2)):
        for label in range(2):
            path = tmp_path / "data" / split / f"class{label}"
            path.mkdir(parents=True)
            for index in range(count):
                image = random.integers(0, 256, (16, 16, 3), dtype=np.uint8)
                Image.fromarray(image).save(path / f"{index}.png")
    return DriftingConfig(
        dataset="folder", data_root=str(tmp_path / "data"), resolution=16, device="cpu",
        output=str(tmp_path / "generator"), mae_output=str(tmp_path / "mae"),
        mae_channels=8, mae_layers=(1, 1, 1, 1), mae_steps=2, mae_batch_size=4,
        mae_finetune_steps=0, mae_warmup_steps=0, hidden_size=32, depth=1,
        heads=4, patch_size=4, class_groups=2, samples_per_class=2, positive_per_class=3,
        negative_per_class=1, train_steps=4, warmup_steps=0,
        sample_count=4, sample_batch_size=3, fid_samples=4, save_every=2, log_every=2,
    )


def test_eager_pipeline_resume_ema_and_checkpoint_inference(tiny_config, monkeypatch):
    torch.set_num_threads(1)
    run_drifting(tiny_config, "pretrain")
    run_drifting(tiny_config, "train")
    complete = load_checkpoint(Path(tiny_config.output) / "latest.pt", "train")
    resumed_config = replace(tiny_config, output=tiny_config.output + "_resume", train_steps=2)
    run_drifting(resumed_config, "train")
    resumed_config.train_steps = 4
    run_drifting(resumed_config, "train")
    resumed = load_checkpoint(Path(resumed_config.output) / "latest.pt", "train")
    for key in ("model", "ema"):
        for name in complete[key]:
            torch.testing.assert_close(complete[key][name], resumed[key][name], rtol=0, atol=0)
    assert resumed["step"] == 4
    assert all(int(value["step"]) == 4 for value in resumed["optimizer"]["state"].values())
    assert any(not torch.equal(complete["model"][name], complete["ema"][name]) for name in complete["model"])
    inference_config = replace(tiny_config, resolution=32, hidden_size=192)
    result = run_drifting(inference_config, "inference")
    assert result["resolution"] == 16 and result["nfe"] == 1
    assert result["weights"] == "ema" and result["class_counts"] == [2, 2]
    samples = sorted(Path(result["samples_dir"]).glob("*.png"))
    assert len(samples) == 4 and Image.open(samples[0]).size == (16, 16)

    fid = pytest.importorskip("cleanfid.fid")
    def fake_fid(generated, reference, **kwargs):
        assert len(list(Path(generated).glob("*.png"))) == 4
        assert len(list(Path(reference).glob("*.png"))) == 4
        assert kwargs["mode"] == "clean" and kwargs["use_dataparallel"] is False
        return 42.0
    monkeypatch.setattr(fid, "compute_fid", fake_fid)
    result = run_drifting(tiny_config, "fid")
    assert result["fid"] == 42.0 and result["reference_count"] == 4
    assert result["reference_root"] == str(Path(tiny_config.data_root) / "val")
    saved = json.loads((Path(tiny_config.output) / "fid.json").read_text())
    assert saved["checkpoint_sha256"] == result["checkpoint_sha256"]


def test_resume_rejects_changed_data_and_old_checkpoint(tiny_config):
    run_drifting(tiny_config, "pretrain")
    changed = Path(tiny_config.data_root) / "train" / "class0" / "0.png"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(changed)
    with pytest.raises(ValueError, match="data"):
        run_drifting(tiny_config, "pretrain")
    old = Path(tiny_config.output).parent / "old.pt"
    torch.save({"generator": {}, "step": 100}, old)
    with pytest.raises(ValueError, match="Incompatible"):
        load_checkpoint(old, "train")


def test_folder_cannot_fall_back_to_validation(tmp_path):
    path = tmp_path / "val" / "class0"
    path.mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(path / "0.png")
    config = DriftingConfig(dataset="folder", data_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="training split"):
        load_dataset(config)


def test_main_imagenette_paths_and_defaults(monkeypatch):
    import diffusionpack.drifting.main as entry
    monkeypatch.setattr("sys.argv", ["main.py", "--dataset", "imagenette", "--action", "check"])
    monkeypatch.setattr(entry, "run_drifting", lambda config, action: (config, action))
    config, action = entry.main()
    assert action == "check" and config.resolution == 64
    assert config.patch_size == 4 and config.mae_input_patch_size == 2
    assert Path(config.data_root).is_absolute()


def test_fid_reference_override_precedes_generation(tmp_path, monkeypatch):
    pytest.importorskip("cleanfid")
    import diffusionpack.drifting.evaluate as evaluation
    trained = DriftingConfig(dataset="folder", data_root="/old/machine/images")
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"format_version": 2, "stage": "train", "config": asdict(trained),
                "data": {"classes": ["class0", "class1"]}}, checkpoint)
    config = replace(trained, data_root=str(tmp_path / "new_images"), checkpoint=str(checkpoint),
                     output=str(tmp_path / "output"), fid_samples=2)
    observed = []
    def missing_reference(settings, split):
        observed.append((settings.data_root, split))
        raise FileNotFoundError("reference not prepared")
    monkeypatch.setattr(evaluation, "load_dataset", missing_reference)
    with pytest.raises(FileNotFoundError, match="not prepared"):
        run_drifting(config, "fid")
    assert observed == [(config.data_root, "val")]
    assert not Path(config.output).exists()


def test_explicit_fid_folder_is_used_for_imagenette(tmp_path):
    path = tmp_path / "reference" / "class0"
    path.mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(path / "0.png")
    config = DriftingConfig(dataset="imagenette", data_root="/missing/imagenette",
                            fid_reference_dir=str(path.parent))
    dataset = load_dataset(config, "val")
    assert len(dataset) == 1 and dataset.root == path.parent.resolve()
