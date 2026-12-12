from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms, utils

from .config import DriftingConfig
from .dit import DriftingDiT
from .loss import drifting_loss
from .mae import ResNetMAE


def run_drifting(config, action):
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize(config.resolution),
        transforms.CenterCrop(config.resolution),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    output = Path(config.output)
    mae_output = Path(config.mae_output)
    output.mkdir(parents=True, exist_ok=True)
    mae_output.mkdir(parents=True, exist_ok=True)

    if action == "inference":
        state = torch.load(output / "latest.pt", map_location=device, weights_only=False)
        model = DriftingDiT(config.resolution, state["num_classes"], config.hidden_size,
                            config.depth, config.heads, config.patch_size).to(device)
        model.load_state_dict(state["generator"])
        model.eval()
        with torch.no_grad():
            n = config.sample_count
            labels = torch.arange(n, device=device) % state["num_classes"]
            noise = torch.randn(n, 3, config.resolution, config.resolution, device=device)
            style = torch.randint(64, (n, 32), device=device)
            images = model(noise, labels, style)
            utils.save_image(((images.clamp(-1, 1) + 1) / 2).cpu(), output / "samples.png",
                             nrow=max(1, int(n ** 0.5)))
        return images.cpu()

    if config.dataset == "cifar10":
        dataset = datasets.CIFAR10(config.data_root, train=True, download=True, transform=transform)
    elif config.dataset == "folder":
        dataset = datasets.ImageFolder(config.data_root, transform=transform)
    else:
        raise ValueError("dataset must be cifar10 or folder")

    mae = ResNetMAE(config.mae_channels).to(device)
    if action == "pretrain":
        optimizer = torch.optim.AdamW(mae.parameters(), lr=config.learning_rate)
        checkpoint = mae_output / "latest.pt"
        step_start = 0
        if config.resume and checkpoint.exists():
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            mae.load_state_dict(state["mae"])
            optimizer.load_state_dict(state["optimizer"])
            step_start = state["step"]
        loader = torch.utils.data.DataLoader(dataset, batch_size=config.mae_batch_size,
                                             shuffle=True, drop_last=True, num_workers=0)
        iterator = iter(loader)
        mae.train()
        for step in range(step_start, config.mae_steps):
            try:
                images, _ = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                images, _ = next(iterator)
            images = images.to(device)
            mask = (torch.rand(images.shape[0], 1, config.resolution // 2,
                               config.resolution // 2, device=device) < 0.5).float()
            mask = F.interpolate(mask, size=images.shape[-2:], mode="nearest")
            predicted = mae(images * (1 - mask))
            loss = ((predicted - images).square() * mask).sum() / (mask.sum() * 3).clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if (step + 1) % 100 == 0 or step + 1 == config.mae_steps:
                torch.save({"mae": mae.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step + 1}, checkpoint)
                print(f"MAE {step + 1}/{config.mae_steps}: {loss.item():.5f}")
        return checkpoint

    if action != "train":
        raise ValueError("action must be pretrain, train or inference")

    encoder_checkpoint = mae_output / "latest.pt"
    if not encoder_checkpoint.exists():
        raise FileNotFoundError("Pretrain the MAE encoder first")
    mae.load_state_dict(torch.load(encoder_checkpoint, map_location=device, weights_only=False)["mae"])
    mae.eval()
    for parameter in mae.parameters():
        parameter.requires_grad_(False)

    num_classes = len(dataset.classes)
    if config.class_groups > num_classes or config.samples_per_class < 2:
        raise ValueError("Need at least 2 samples per group and enough classes")
    indices = [[] for _ in range(num_classes)]
    for index, label in enumerate(dataset.targets):
        indices[int(label)].append(index)

    model = DriftingDiT(config.resolution, num_classes, config.hidden_size, config.depth,
                        config.heads, config.patch_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    checkpoint = output / "latest.pt"
    step_start = 0
    if config.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["num_classes"] != num_classes:
            raise ValueError("Checkpoint class count differs from dataset")
        model.load_state_dict(state["generator"])
        optimizer.load_state_dict(state["optimizer"])
        step_start = state["step"]

    def as_locations(tensor, groups, samples):
        _, channels, height, width = tensor.shape
        return tensor.reshape(groups, samples, channels, height, width).permute(0, 3, 4, 1, 2).reshape(
            groups * height * width, samples, channels
        )

    model.train()
    for step in range(step_start, config.train_steps):
        selected = torch.randperm(num_classes)[:config.class_groups].tolist()
        labels = torch.tensor(selected, device=device).repeat_interleave(config.samples_per_class)
        real = torch.stack([
            dataset[indices[label][torch.randint(len(indices[label]), ()).item()]][0]
            for label in selected for _ in range(config.samples_per_class)
        ]).to(device)
        noise = torch.randn_like(real)
        generated = model(noise, labels)
        with torch.no_grad():
            real_features = mae.features(real)
        generated_features = mae.features(generated)

        groups, per_group = config.class_groups, config.samples_per_class
        loss = drifting_loss(generated.reshape(groups, per_group, -1),
                             real.reshape(groups, per_group, -1), config.temperatures)
        for g, p in zip(generated_features, real_features):
            loss = loss + drifting_loss(as_locations(g, groups, per_group),
                                        as_locations(p, groups, per_group), config.temperatures)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        if (step + 1) % 100 == 0 or step + 1 == config.train_steps:
            torch.save({"generator": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step + 1, "num_classes": num_classes}, checkpoint)
            print(f"Drifting {step + 1}/{config.train_steps}: {loss.item():.5f}")
    return checkpoint
