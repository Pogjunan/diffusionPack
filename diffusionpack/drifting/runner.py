import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .data import cache_training_data, load_dataset
from .dit import DriftingDiT
from .features import feature_groups
from .loss import drifting_loss
from .mae import ResNetMAE


FORMAT_VERSION = 2
OFFICIAL_COMMIT = "45ff03309633a1dbce51c1a89a0291d255026bef"


def image_loss(mae, generated, positive, negative, cfg_scale, config, details=False):
    groups = cfg_scale.shape[0]
    n_gen = generated.shape[0] // groups
    n_pos = positive.shape[0] // groups
    n_neg = negative.shape[0] // groups
    real = torch.cat((positive.reshape(groups, n_pos, *positive.shape[1:]),
                      negative.reshape(groups, n_neg, *positive.shape[1:])), dim=1)
    with torch.no_grad():
        real_features = mae.activations(real.flatten(0, 1), statistics=config.statistics)
    generated_features = mae.activations(generated, statistics=config.statistics)
    loss = generated.new_zeros(())
    metrics = {}
    for name, features in generated_features.items():
        locations = features.shape[1]
        fixed = real_features[name].reshape(groups, n_pos + n_neg, locations, -1)
        pos = feature_groups(fixed[:, :n_pos].flatten(0, 1), groups, n_pos)
        neg = feature_groups(fixed[:, n_pos:].flatten(0, 1), groups, n_neg)
        gen = feature_groups(features, groups, n_gen)
        weight = (cfg_scale - 1) * (n_gen - 1) / max(1, n_neg)
        weight = weight.repeat_interleave(locations)[:, None].expand(-1, n_neg)
        term, info = drifting_loss(gen, pos, config.temperatures, neg, weight, return_info=True)
        loss = loss + term
        if details:
            metrics[name] = {"loss": float(term.detach()),
                             "scale": float(info["scale"]),
                             "drift_rms": float(info["drift_rms"])}
    return loss, metrics


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path, stage, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("format_version") != FORMAT_VERSION or state.get("stage") != stage:
        raise ValueError("Incompatible Drifting checkpoint. Use a new output directory and retrain v2.")
    return state


def save_checkpoint(path, model, ema, optimizer, step, config, stage, data, signature, seconds):
    state = {
        "format_version": FORMAT_VERSION, "official_commit": OFFICIAL_COMMIT,
        "stage": stage, "step": step, "config": asdict(config), "data": data,
        "signature": signature, "model": model.state_dict(), "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "training_seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": str(torch.__version__),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_drifting(config, action):
    if action not in ("all", "pretrain", "train", "inference", "fid", "check"):
        raise ValueError("Unknown Drifting action")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else torch.device(config.device)
    if action in ("inference", "fid"):
        from .evaluate import evaluate
        return evaluate(config, action, device)
    if not (1 <= config.cfg_min <= config.cfg_max):
        raise ValueError("CFG must satisfy 1 <= cfg_min <= cfg_max")
    if config.negative_per_class < 0 or (config.cfg_max > 1 and config.negative_per_class == 0):
        raise ValueError("CFG above 1 requires unconditional negative samples")
    if not (0 < config.mae_mask_ratio < 1):
        raise ValueError("MAE mask ratio must be between 0 and 1")
    if min(config.class_groups, config.positive_per_class, config.mae_batch_size,
           config.log_every, config.save_every, config.mae_steps, config.train_steps) < 1 or config.samples_per_class < 2:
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

    if action == "all":
        from cleanfid import fid
        validation = load_dataset(config, "val")
        if len(validation) < 2:
            raise ValueError("FID needs at least two reference images")
        training = load_dataset(config, "train")
        if list(training.classes) != list(validation.classes):
            raise ValueError("Training and validation class order differs")
        if config.dataset == "folder" and Path(validation.root).resolve().is_relative_to(Path(training.root).resolve()):
            raise ValueError("FID reference must be separate from the training folder")
        del training
        del validation
        run_drifting(config, "pretrain")
        run_drifting(config, "train")
        run_drifting(config, "inference")
        return run_drifting(config, "fid")

    if action == "check":
        classes = 10 if config.dataset in ("cifar10", "imagenette") else 2
        mae = ResNetMAE(config.mae_channels, config.mae_layers, config.mae_input_patch_size, classes).to(device)
        mae.eval().requires_grad_(False)
        model = DriftingDiT(config.resolution, classes, config.hidden_size, config.depth,
                            config.heads, config.patch_size).to(device)
        noise = torch.randn(4, 3, config.resolution, config.resolution, device=device)
        labels = torch.tensor([0, 0, 1, 1], device=device)
        style = torch.randint(64, (4, 32), device=device)
        images = model(noise, labels, style, torch.ones(4, device=device))
        real = torch.randn_like(images).clamp(-1, 1)
        loss, terms = image_loss(mae, images, real, real[:0], torch.ones(2, device=device), config, True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        if not torch.isfinite(loss) or any(p.grad is not None for p in mae.parameters()):
            raise RuntimeError("Non-finite loss or unexpected MAE parameter gradient")
        result = {"synthetic_check_only": True, "resolution": config.resolution, "classes": classes,
                  "generator_parameters": sum(p.numel() for p in model.parameters()),
                  "mae_parameters": sum(p.numel() for p in mae.parameters()),
                  "feature_terms": len(terms), "loss": float(loss.detach()),
                  "gradient_norm": float(grad_norm), "device": str(device)}
        print(json.dumps(result, indent=2))
        return result

    print(f"Caching {config.dataset} training images from {config.data_root}", flush=True)
    images, targets, data = cache_training_data(config)
    classes = len(data["classes"])
    if config.class_groups > classes:
        raise ValueError("class_groups exceeds dataset classes")
    mae = ResNetMAE(config.mae_channels, config.mae_layers, config.mae_input_patch_size, classes).to(device)
    output = Path(config.mae_output if action == "pretrain" else config.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    if checkpoint.exists() and not config.resume:
        raise FileExistsError("Output already has a checkpoint; choose a new output for a fresh run")

    shared = ("seed", "horizontal_flip", "weight_decay", "beta2", "grad_clip",
              "mae_channels", "mae_layers", "mae_input_patch_size")
    if action == "pretrain":
        keys = shared + ("mae_batch_size", "mae_mask_patch_size", "mae_mask_ratio",
                         "mae_learning_rate", "mae_warmup_steps", "mae_ema_decay",
                         "mae_finetune_steps", "mae_finetune_warmup", "mae_cls_weight")
        signature = {name: getattr(config, name) for name in keys}
        if config.mae_finetune_steps:
            signature["mae_steps"] = config.mae_steps
        model = mae
        total_steps, learning_rate = config.mae_steps, config.mae_learning_rate
        warmup_steps, decay = config.mae_warmup_steps, config.mae_ema_decay
    else:
        mae_path = Path(config.mae_output) / "latest.pt"
        state = load_checkpoint(mae_path, "pretrain", device)
        if state["data"] != data:
            raise ValueError("MAE checkpoint training data or class order differs from this run")
        for name in ("mae_channels", "mae_layers", "mae_input_patch_size"):
            if state["config"][name] != getattr(config, name):
                raise ValueError(f"MAE checkpoint configuration differs: {name}")
        mae.load_state_dict(state["ema"])
        del state
        mae.eval().requires_grad_(False)
        keys = shared + ("class_groups", "samples_per_class", "positive_per_class", "negative_per_class",
                         "hidden_size", "depth", "heads", "patch_size", "statistics", "temperatures",
                         "cfg_min", "cfg_max", "cfg_power", "learning_rate", "warmup_steps", "ema_decay")
        signature = {name: getattr(config, name) for name in keys}
        signature["mae_checkpoint_sha256"] = checkpoint_digest(mae_path)
        model = DriftingDiT(config.resolution, classes, config.hidden_size, config.depth,
                            config.heads, config.patch_size).to(device)
        total_steps, learning_rate = config.train_steps, config.learning_rate
        warmup_steps, decay = config.warmup_steps, config.ema_decay
        indices = [torch.where(targets == label)[0] for label in range(classes)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  betas=(0.9, config.beta2), weight_decay=config.weight_decay, eps=1e-8)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    step_start, prior_seconds = 0, 0.0
    if checkpoint.exists():
        state = load_checkpoint(checkpoint, action, device)
        if state["data"] != data or state["signature"] != signature:
            raise ValueError("Training configuration, data or MAE checkpoint changed; use a new output directory")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
        step_start, prior_seconds = state["step"], state["training_seconds"]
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
            mask = (torch.rand(len(real), 1, config.resolution // mask_patch,
                               config.resolution // mask_patch, device=device) < config.mae_mask_ratio).float()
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
            selected = torch.randperm(classes)[:groups].tolist()
            positive_ids = torch.cat([indices[label][torch.randint(len(indices[label]), (n_pos,), device=images.device)]
                                      for label in selected])
            negative_ids = torch.randint(len(images), (groups * n_neg,), device=images.device)
            positive, negative = images[positive_ids].to(device), images[negative_ids].to(device)
            if config.horizontal_flip:
                for real in (positive, negative):
                    flip = torch.rand(len(real), 1, 1, 1, device=device) < 0.5
                    real.copy_(torch.where(flip, real.flip(-1), real))
            fraction = torch.rand(groups, device=device)
            power = 1 - config.cfg_power
            if abs(power) < 1e-6:
                cfg_scale = torch.exp(math.log(config.cfg_min) + fraction * math.log(config.cfg_max / config.cfg_min))
            else:
                cfg_scale = (config.cfg_min**power + fraction * (config.cfg_max**power - config.cfg_min**power)) ** (1 / power)
            labels = torch.tensor(selected, device=device).repeat_interleave(n_gen)
            noise = torch.randn(groups * n_gen, 3, config.resolution, config.resolution, device=device)
            style = torch.randint(64, (groups * n_gen, 32), device=device)
            generated = model(noise, labels, style, cfg_scale.repeat_interleave(n_gen))
            loss, feature_metrics = image_loss(mae, generated, positive, negative, cfg_scale, config, log_step)
            metrics = {"features": feature_metrics} if log_step else {}
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters()):
                average.lerp_(parameter, 1 - decay)
        if log_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            metrics.update(step=step + 1, loss=float(loss.detach()), gradient_norm=float(grad_norm),
                           lr=lr, training_seconds=prior_seconds + time.perf_counter() - started,
                           samples_seen=(step + 1) * (config.mae_batch_size if action == "pretrain" else config.class_groups * config.samples_per_class))
            with open(output / "metrics.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics) + "\n")
            print(f"{action} {step + 1}/{total_steps}: loss={metrics['loss']:.5f} grad={metrics['gradient_norm']:.3f} lr={lr:.3g}", flush=True)
        if (step + 1) % config.save_every == 0 or step + 1 == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = prior_seconds + time.perf_counter() - started
            save_checkpoint(checkpoint, model, ema, optimizer, step + 1, config, action, data, signature, seconds)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    summary = {"stage": action, "step": total_steps, "parameters": parameters,
               "training_seconds": prior_seconds + time.perf_counter() - started,
               "device": str(device), "torch_version": str(torch.__version__),
               "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "data": data, "config": asdict(config), "official_commit": OFFICIAL_COMMIT}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return checkpoint
