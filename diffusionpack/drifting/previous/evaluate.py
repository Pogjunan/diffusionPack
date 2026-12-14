from dataclasses import replace
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch
from torchvision import utils

from .config import DriftingConfig
from .data import load_dataset
from .dit import DriftingDiT


FORMAT_VERSION = 4


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path, stage, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("format_version") not in (2, 3, FORMAT_VERSION) or state.get("stage") != stage:
        raise ValueError("Incompatible checkpoint. Use a new output directory for the author-aligned run.")
    return state


def evaluate(config, action, device):
    if action == "fid":
        from cleanfid import fid
    count = config.fid_samples if action == "fid" else config.sample_count
    if count < (2 if action == "fid" else 1) or config.sample_batch_size < 1:
        raise ValueError("Invalid generation count or batch size")
    if config.inference_cfg < 1:
        raise ValueError("inference_cfg must be at least 1")
    checkpoint = Path(config.checkpoint) if config.checkpoint else Path(config.output) / "latest.pt"
    state = load_checkpoint(checkpoint, "train", "cpu")
    trained = DriftingConfig(**state["config"])
    classes = state["data"]["classes"]
    reference = None
    if action == "fid":
        reference_config = replace(trained, data_root=config.data_root or trained.data_root,
                                   fid_reference_dir=config.fid_reference_dir or trained.fid_reference_dir)
        reference = load_dataset(reference_config, "val")
        if list(reference.classes) != classes:
            raise ValueError("FID reference class order differs from checkpoint")
        if len(reference) < 2:
            raise ValueError("FID needs at least two reference images")
        if trained.dataset == "folder":
            train_root = Path(reference_config.data_root).resolve()
            if (train_root / "train").is_dir():
                train_root = train_root / "train"
            if Path(reference.root).resolve().is_relative_to(train_root):
                raise ValueError("FID reference must be separate from the training folder")
    model = DriftingDiT(trained.resolution, len(classes), trained.hidden_size, trained.depth,
                        trained.heads, trained.patch_size).to(device)
    model.load_state_dict(state["ema"] if config.use_ema else state["model"])
    model.eval().requires_grad_(False)
    step = state["step"]
    del state
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix=f"{action}_{step}_", dir=output))
    random = torch.Generator(device=device).manual_seed(config.sample_seed)
    resolution = trained.resolution
    forward_seconds, clipped, elements = 0.0, 0, 0
    preview = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    raw_square, raw_max = 0.0, 0.0
    for start in range(0, count, config.sample_batch_size):
        batch = min(config.sample_batch_size, count - start)
        labels = torch.arange(start, start + batch, device=device) % len(classes)
        noise = torch.randn(batch, 3, resolution, resolution, generator=random, device=device)
        style = torch.randint(64, (batch, 32), generator=random, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_start = time.perf_counter()
        with torch.no_grad():
            raw = model(noise, labels, style, config.inference_cfg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter() - forward_start
        if not torch.isfinite(raw).all():
            raise RuntimeError("Generator produced non-finite pixels")
        clipped += int((raw.abs() > 1).sum())
        elements += raw.numel()
        raw_square += float(raw.float().square().sum())
        raw_max = max(raw_max, float(raw.abs().max()))
        images = ((raw.clamp(-1, 1) + 1) / 2).cpu()
        for offset, image in enumerate(images):
            index = start + offset
            utils.save_image(image, destination / f"{index:06d}_class{index % len(classes):03d}.png")
        if start < config.sample_count:
            preview.append(images[:config.sample_count - start])
    generation_seconds = time.perf_counter() - started
    if preview:
        utils.save_image(torch.cat(preview), output / f"preview_{destination.name}.png", nrow=10)
        utils.save_image(torch.cat(preview), output / "samples.png", nrow=10)
    result = {
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checkpoint_digest(checkpoint),
        "step": step, "weights": "ema" if config.use_ema else "raw", "cfg_scale": config.inference_cfg,
        "seed": config.sample_seed, "count": count, "batch_size": config.sample_batch_size,
        "class_counts": [count // len(classes) + int(i < count % len(classes)) for i in range(len(classes))],
        "class_order": classes, "resolution": resolution, "nfe": 1,
        "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
        "forward_seconds": forward_seconds, "forward_ms_per_image": forward_seconds * 1000 / count,
        "generation_and_png_seconds": generation_seconds, "clipped_pixel_fraction": clipped / elements,
        "raw_rms": (raw_square / elements) ** 0.5, "raw_max_abs": raw_max,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "samples_dir": str(destination.resolve()), "torch_version": str(torch.__version__),
    }
    if action == "fid":
        fid_started = time.perf_counter()
        reference_hash = hashlib.sha256()
        reference_counts = [0] * len(classes)
        with tempfile.TemporaryDirectory(prefix="fid_reference_", dir=output) as temporary:
            for index in range(len(reference)):
                image, label = reference[index]
                utils.save_image((image + 1) / 2, Path(temporary) / f"{index:06d}.png")
                reference_hash.update((Path(temporary) / f"{index:06d}.png").read_bytes())
                reference_counts[label] += 1
            value = fid.compute_fid(str(destination), temporary, mode="clean", device=device,
                                    batch_size=config.sample_batch_size, num_workers=0, use_dataparallel=False)
        result.update(fid=float(value), fid_mode="clean", clean_fid_version=version("clean-fid"),
                      reference_count=len(reference),
                      reference_root=str(Path(getattr(reference, "_image_root", reference.root)).resolve()),
                      reference_sha256=reference_hash.hexdigest(), reference_class_counts=reference_counts,
                      reference_split=("custom_folder" if reference_config.fid_reference_dir else
                                       "test" if trained.dataset == "cifar10" else "val"),
                      fid_seconds=time.perf_counter() - fid_started)
    (destination / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    weights = result["weights"]
    (output / f"{action}_{weights}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / f"{action}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result
