import argparse
import copy
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from diffusionpack.drifting.previous.config import DriftingConfig
from diffusionpack.drifting.previous.data import cache_training_data, load_dataset, ReferenceBank, reference_images
from diffusionpack.drifting.previous.dit import DriftingDiT
from diffusionpack.drifting.previous.evaluate import FORMAT_VERSION, checkpoint_digest, load_checkpoint, evaluate
from diffusionpack.drifting.previous.features import FeatureModel, ConvNeXtFeatures
from diffusionpack.drifting.previous.loss import ResNetMAE, image_loss


OFFICIAL_COMMIT = "45ff03309633a1dbce51c1a89a0291d255026bef"
ACTIONS = ("all", "pretrain", "mae-check", "train", "inference", "fid", "check")


def sample_cfg(config, groups, device):
    fraction = torch.rand(groups, device=device)
    power = 1 - config.cfg_power
    if abs(power) < 1e-6:
        cfg = torch.exp(math.log(config.cfg_min) + fraction * math.log(config.cfg_max / config.cfg_min))
    else:
        cfg = (config.cfg_min**power + fraction * (config.cfg_max**power - config.cfg_min**power)) ** (1 / power)
    return torch.where(torch.rand(groups, device=device) < config.no_cfg_fraction, 1.0, cfg)


def save_checkpoint(path, model, ema, optimizer, step, config, stage, data, signature, seconds, references=None):
    state = {
        "format_version": FORMAT_VERSION, "official_commit": OFFICIAL_COMMIT,
        "stage": stage, "step": step, "config": asdict(config), "data": data,
        "signature": signature, "model": model.state_dict(), "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "training_seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": str(torch.__version__), "references": references,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_drifting(config, action):
    if action not in ACTIONS:
        raise ValueError("Unknown Drifting action")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else torch.device(config.device)
    if action in ("inference", "fid"):
        return evaluate(config, action, device)
    if not (1 <= config.cfg_min <= config.cfg_max) or not (0 <= config.no_cfg_fraction <= 1):
        raise ValueError("Invalid CFG settings")
    if config.negative_per_class < 0 or (config.cfg_max > 1 and config.negative_per_class == 0):
        raise ValueError("CFG above 1 requires unconditional negative samples")
    if not (0 < config.mae_mask_ratio < 1):
        raise ValueError("MAE mask ratio must be between 0 and 1")
    if min(config.class_groups, config.positive_per_class, config.mae_batch_size, config.log_every,
           config.save_every, config.mae_steps, config.train_steps, config.feature_batch_size,
           config.reference_batch_size, config.positive_bank_size, config.negative_bank_size) < 1 or config.samples_per_class < 2:
        raise ValueError("Invalid training batch size, step count or interval")
    if not (0 <= config.ema_decay < 1 and 0 <= config.mae_ema_decay < 1):
        raise ValueError("EMA decay must be in [0, 1)")
    mask_patch = config.mae_input_patch_size * config.mae_mask_patch_size
    if config.resolution % mask_patch or config.resolution % (8 * config.mae_input_patch_size):
        raise ValueError("Resolution must be divisible by mask patch and 8 * MAE input patch")
    if config.mae_finetune_steps > config.mae_steps:
        raise ValueError("mae_finetune_steps must not exceed mae_steps")
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats(device)
        if config.bf16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unavailable; use --no-bf16")

    if action == "all":
        from cleanfid import fid
        validation = load_dataset(config, "val")
        training = load_dataset(config, "train")
        if len(validation) < 2 or list(training.classes) != list(validation.classes):
            raise ValueError("Invalid FID reference or differing class order")
        if config.dataset == "folder" and Path(validation.root).resolve().is_relative_to(Path(training.root).resolve()):
            raise ValueError("FID reference must be separate from the training folder")
        del training, validation
        run_drifting(config, "pretrain")
        run_drifting(config, "mae-check")
        run_drifting(config, "train")
        run_drifting(config, "inference")
        return run_drifting(config, "fid")

    if action == "mae-check":
        return validate_mae(config, device)

    if action == "check":
        classes = 10 if config.dataset in ("cifar10", "imagenette") else 2
        mae = ResNetMAE(config.mae_channels, config.mae_layers, config.mae_input_patch_size, classes).to(device)
        convnext = ConvNeXtFeatures(config.convnext_model, revision=config.convnext_revision).to(device) if config.use_convnext else None
        features = FeatureModel(mae, convnext, config.feature_batch_size, config.feature_checkpoint)
        model = DriftingDiT(config.resolution, classes, config.hidden_size, config.depth, config.heads, config.patch_size).to(device)
        noise = torch.randn(4, 3, config.resolution, config.resolution, device=device)
        labels = torch.tensor([0, 0, 1, 1], device=device)
        style = torch.randint(64, (4, 32), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.bf16 and device.type == "cuda"):
            images = model(noise, labels, style, torch.ones(4, device=device))
        real = torch.randn_like(images).clamp(-1, 1)
        loss, terms = image_loss(features, images, real, real[:0], torch.ones(2, device=device), config, True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        if not torch.isfinite(loss) or any(p.grad is not None for p in features.parameters()):
            raise RuntimeError("Non-finite loss or unexpected feature parameter gradient")
        result = {"synthetic_check_only": True, "resolution": config.resolution, "classes": classes,
                  "generator_parameters": sum(p.numel() for p in model.parameters()),
                  "mae_parameters": sum(p.numel() for p in mae.parameters()), "use_convnext": config.use_convnext,
                  "feature_terms": len(terms), "loss": float(loss.detach()), "gradient_norm": float(grad_norm), "device": str(device)}
        print(json.dumps(result, indent=2))
        return result

    print(f"Caching {config.dataset} training images from {config.data_root}", flush=True)
    images, targets, data = cache_training_data(config)
    classes = len(data["classes"])
    mae = ResNetMAE(config.mae_channels, config.mae_layers, config.mae_input_patch_size, classes).to(device)
    output = Path(config.mae_output if action == "pretrain" else config.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    if checkpoint.exists() and not config.resume:
        raise FileExistsError("Output already has a checkpoint; choose a new output for a fresh run")
    shared = ("seed", "horizontal_flip", "weight_decay", "beta2", "grad_clip", "mae_channels", "mae_layers", "mae_input_patch_size")
    references = None
    if action == "pretrain":
        keys = shared + ("mae_batch_size", "mae_mask_patch_size", "mae_mask_ratio", "mae_learning_rate", "mae_warmup_steps",
                         "mae_ema_decay", "mae_finetune_steps", "mae_finetune_warmup", "mae_cls_weight")
        signature = {name: getattr(config, name) for name in keys}
        if config.mae_finetune_steps:
            signature["mae_steps"] = config.mae_steps
        model = mae
        total_steps, learning_rate = config.mae_steps, config.mae_learning_rate
        warmup_steps, decay = config.mae_warmup_steps, config.mae_ema_decay
    else:
        mae_path = Path(config.mae_output) / "latest.pt"
        state = load_checkpoint(mae_path, "pretrain", "cpu")
        if state["data"] != data:
            raise ValueError("MAE checkpoint training data or class order differs from this run")
        for name in ("mae_channels", "mae_layers", "mae_input_patch_size"):
            if state["config"][name] != getattr(config, name):
                raise ValueError(f"MAE checkpoint configuration differs: {name}")
        mae.load_state_dict(state["ema"])
        del state
        mae.eval().requires_grad_(False)
        convnext = ConvNeXtFeatures(config.convnext_model, revision=config.convnext_revision).to(device) if config.use_convnext else None
        features = FeatureModel(mae, convnext, config.feature_batch_size, config.feature_checkpoint)
        keys = shared + ("class_groups", "samples_per_class", "positive_per_class", "negative_per_class",
                         "reference_batch_size", "positive_bank_size", "negative_bank_size", "hidden_size", "depth", "heads",
                         "patch_size", "statistics", "use_convnext", "convnext_model", "convnext_revision", "feature_batch_size", "feature_checkpoint",
                         "bf16", "temperatures", "cfg_min", "cfg_max", "cfg_power", "no_cfg_fraction", "learning_rate",
                         "warmup_steps", "ema_decay")
        signature = {name: getattr(config, name) for name in keys}
        signature["mae_checkpoint_sha256"] = checkpoint_digest(mae_path)
        if convnext is not None:
            digest = hashlib.sha256()
            for name, value in convnext.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            signature["convnext_sha256"] = digest.hexdigest()
        model = DriftingDiT(config.resolution, classes, config.hidden_size, config.depth, config.heads, config.patch_size).to(device)
        total_steps, learning_rate = config.train_steps, config.learning_rate
        warmup_steps, decay = config.warmup_steps, config.ema_decay
        positive_bank = ReferenceBank(classes, config.positive_bank_size)
        negative_bank = ReferenceBank(1, config.negative_bank_size)
        reference_batch = min(len(images), config.reference_batch_size)
        if reference_batch < config.class_groups:
            raise ValueError("Reference batch must contain at least class_groups entries")
        order, cursor = torch.randperm(len(images)), 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, config.beta2), weight_decay=config.weight_decay, eps=1e-8)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    step_start, prior_seconds = 0, 0.0
    if checkpoint.exists():
        state = load_checkpoint(checkpoint, action, device)
        if action == "train" and state["format_version"] != FORMAT_VERSION:
            raise ValueError("Older generator checkpoint uses a different training version; use a new output directory")
        if state["data"] != data or state["signature"] != signature:
            raise ValueError("Training configuration, data or MAE checkpoint changed; use a new output directory")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        if action == "train":
            references = state["references"]
            positive_bank.load_state_dict(references["positive"])
            negative_bank.load_state_dict(references["negative"])
            order, cursor = references["order"].cpu(), references["cursor"]
        step_start, prior_seconds = state["step"], state["training_seconds"]
        del state
    if step_start > total_steps:
        raise ValueError("Checkpoint step exceeds requested total steps")
    model.train()
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{action}: {parameters:,} parameters, {device}, steps {step_start} -> {total_steps}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for step in range(step_start, total_steps):
        log_step = step == step_start or (step + 1) % config.log_every == 0 or step + 1 == total_steps
        lr = learning_rate * min(1.0, step / max(1, warmup_steps)) if warmup_steps else learning_rate
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        if action == "pretrain":
            selected = torch.randint(len(images), (config.mae_batch_size,), device=images.device)
            real, labels = images[selected].to(device), targets[selected].to(device)
            if config.horizontal_flip:
                flip = torch.rand(len(real), 1, 1, 1, device=device) < 0.5
                real = torch.where(flip, real.flip(-1), real)
            mask = (torch.rand(len(real), 1, config.resolution // mask_patch, config.resolution // mask_patch,
                               device=device) < config.mae_mask_ratio).float()
            mask = mask.repeat_interleave(mask_patch, -2).repeat_interleave(mask_patch, -1)
            reconstructed, logits = model(real * (1 - mask), return_logits=True)
            masked_error = ((reconstructed - real).square() * mask).sum((1, 2, 3))
            masked_count = mask.sum((1, 2, 3)) + 1e-8
            recon_loss = (masked_error / masked_count).mean() * config.mae_input_patch_size**2
            finetune_start = total_steps - config.mae_finetune_steps
            cls_weight = config.mae_cls_weight * min(1.0, max(0, step - finetune_start) / max(1, config.mae_finetune_warmup))
            cls_loss = F.cross_entropy(logits, labels)
            loss = (1 - cls_weight) * recon_loss + cls_weight * cls_loss
            metrics = {"masked_rgb_mse": float((masked_error / (3 * masked_count)).mean().detach()),
                       "classification_loss": float(cls_loss.detach()), "classification_weight": cls_weight} if log_step else {}
        else:
            groups, n_gen = config.class_groups, config.samples_per_class
            n_pos, n_neg = config.positive_per_class, config.negative_per_class
            if cursor + reference_batch > len(order):
                order, cursor = torch.randperm(len(images)), 0
            source_ids = order[cursor:cursor + reference_batch]
            cursor += reference_batch
            source_labels = targets[source_ids.to(targets.device)].cpu()
            flips = torch.rand(reference_batch) < 0.5 if config.horizontal_flip else torch.zeros(reference_batch, dtype=torch.bool)
            positive_bank.add(source_ids, source_labels, flips)
            negative_bank.add(source_ids, torch.zeros_like(source_labels), flips)
            selected = source_labels[torch.randperm(reference_batch)[:groups]]
            positive = reference_images(images, positive_bank, selected, n_pos, device)
            negative = reference_images(images, negative_bank, torch.zeros_like(selected), n_neg, device)
            cfg_scale = sample_cfg(config, groups, device)
            labels = selected.to(device).repeat_interleave(n_gen)
            noise = torch.randn(groups * n_gen, 3, config.resolution, config.resolution, device=device)
            style = torch.randint(64, (groups * n_gen, 32), device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config.bf16 and device.type == "cuda"):
                generated = model(noise, labels, style, cfg_scale.repeat_interleave(n_gen))
            loss, feature_metrics = image_loss(features, generated, positive, negative, cfg_scale, config, log_step)
            if log_step:
                raw = generated.detach().float()
                metrics = {"features": feature_metrics, "raw_rms": float(raw.square().mean().sqrt()),
                           "raw_max_abs": float(raw.abs().max()), "outside_fraction": float((raw.abs() > 1).float().mean()),
                           "bank_positive_min": int(positive_bank.count.min()), "bank_negative_count": int(negative_bank.count[0])}
            else:
                metrics = {}
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters()):
                average.lerp_(parameter, 1 - decay)
        if log_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            metrics.update(step=step + 1, loss=float(loss.detach()), gradient_norm=float(grad_norm), lr=lr,
                           training_seconds=prior_seconds + time.perf_counter() - started,
                           samples_seen=(step + 1) * (config.mae_batch_size if action == "pretrain" else config.class_groups * config.samples_per_class))
            with open(output / "metrics.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics) + "\n")
            print(f"{action} {step + 1}/{total_steps}: loss={metrics['loss']:.5f} grad={metrics['gradient_norm']:.3f} lr={lr:.3g}", flush=True)
        if (step + 1) % config.save_every == 0 or step + 1 == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if action == "train":
                references = {"positive": positive_bank.state_dict(), "negative": negative_bank.state_dict(), "order": order, "cursor": cursor}
            seconds = prior_seconds + time.perf_counter() - started
            save_checkpoint(checkpoint, model, ema, optimizer, step + 1, config, action, data, signature, seconds, references)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    summary = {"stage": action, "step": total_steps, "parameters": parameters,
               "training_seconds": prior_seconds + time.perf_counter() - started, "device": str(device),
               "torch_version": str(torch.__version__), "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "data": data, "config": asdict(config), "official_commit": OFFICIAL_COMMIT}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return checkpoint


@torch.no_grad()
def validate_mae(config, device):
    path = Path(config.mae_output) / "latest.pt"
    state = load_checkpoint(path, "pretrain", "cpu")
    trained = type(config)(**state["config"])
    trained = replace(trained, data_root=config.data_root or trained.data_root, fid_reference_dir="")
    dataset = load_dataset(trained, "val")
    if list(dataset.classes) != state["data"]["classes"]:
        raise ValueError("MAE validation class order differs from training")
    count = min(config.mae_validation_count, len(dataset))
    if count < 1:
        raise ValueError("Empty MAE validation set")
    model = ResNetMAE(trained.mae_channels, trained.mae_layers, trained.mae_input_patch_size, len(dataset.classes)).to(device)
    model.load_state_dict(state["ema"])
    model.eval().requires_grad_(False)
    random = torch.Generator().manual_seed(config.seed + 1)
    selected = torch.randperm(len(dataset), generator=random)[:count]
    p = trained.mae_input_patch_size * trained.mae_mask_patch_size
    size = trained.resolution
    masked_error, baseline_error, masked_count, correct = 0.0, 0.0, 0, 0
    for indices in selected.split(trained.mae_batch_size):
        batch = [dataset[int(i)] for i in indices]
        images = torch.stack([item[0] for item in batch]).to(device)
        labels = torch.tensor([item[1] for item in batch], device=device)
        mask = (torch.rand(len(batch), 1, size // p, size // p, generator=random) < trained.mae_mask_ratio).to(device)
        mask = mask.repeat_interleave(p, -2).repeat_interleave(p, -1)
        reconstructed = model(images * (~mask))
        _, logits = model(images, return_logits=True)
        masked_error += float(((reconstructed - images).square() * mask).sum())
        baseline_error += float((images.square() * mask).sum())
        masked_count += 3 * int(mask.sum())
        correct += int((logits.argmax(1) == labels).sum())
    if masked_count == 0:
        raise RuntimeError("No masked validation pixels")
    result = {"step": state["step"], "weights": "ema", "count": count, "resolution": size,
              "masked_rgb_mse": masked_error / masked_count, "zero_fill_mse": baseline_error / masked_count,
              "unmasked_classifier_accuracy": correct / count, "checkpoint_sha256": checkpoint_digest(path),
              "validation_seed": config.seed + 1, "class_order": list(dataset.classes)}
    (path.parent / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a pixel-space Drifting Model.")
    parser.add_argument("--action", choices=ACTIONS, default="all")
    for field in fields(DriftingConfig):
        name = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=None)
        elif field.type is tuple:
            parser.add_argument(name, nargs="+", type=int if field.name == "mae_layers" else float)
        else:
            parser.add_argument(name, type=field.type)
    args = vars(parser.parse_args())
    action = args.pop("action")
    options = {key: value for key, value in args.items() if value is not None}
    dataset = options.get("dataset", "cifar10")
    resolution = options.get("resolution", 32 if dataset == "cifar10" else 64)
    options.setdefault("resolution", resolution)
    dataset_name = "cifar" if dataset == "cifar10" else dataset
    options.setdefault("output", f"runs/drifting_{dataset_name}{resolution}_repro")
    options.setdefault("mae_output", f"runs/drifting_{dataset_name}{resolution}_mae_repro")
    options.setdefault("patch_size", max(1, resolution // 16))
    options.setdefault("mae_input_patch_size", max(1, resolution // 32))
    for name in ("mae_layers", "temperatures"):
        if name in options:
            options[name] = tuple(options[name])
    config = DriftingConfig(**options)
    if action == "fid" and "data_root" not in options:
        config.data_root = ""
    root = Path(__file__).resolve().parents[3]
    for name in ("data_root", "output", "mae_output", "checkpoint", "fid_reference_dir"):
        value = getattr(config, name)
        if value:
            setattr(config, name, str(root / Path(value).expanduser()))
    return run_drifting(config, action)


if __name__ == "__main__":
    main()
