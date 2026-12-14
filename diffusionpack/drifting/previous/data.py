import hashlib
from pathlib import Path

import torch
from torchvision import datasets, transforms


def load_dataset(config, split="train"):
    transform = transforms.Compose([
        transforms.Resize(config.resolution, antialias=True),
        transforms.CenterCrop(config.resolution),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    if split == "val" and config.fid_reference_dir:
        return datasets.ImageFolder(Path(config.fid_reference_dir).expanduser().resolve(), transform=transform)
    root = Path(config.data_root).expanduser().resolve()
    if config.dataset == "cifar10":
        return datasets.CIFAR10(root, train=split == "train", download=True, transform=transform)
    if config.dataset == "imagenette":
        dataset = datasets.Imagenette(root, split=split, size="320px", download=True, transform=transform)
        dataset.classes = list(dataset.wnids)
        dataset.targets = [label for _, label in dataset._samples]
        return dataset
    if config.dataset != "folder":
        raise ValueError("dataset must be cifar10, imagenette or folder")
    path = root / split
    if not path.is_dir() and split == "train":
        if any((root / name).is_dir() for name in ("val", "valid", "test")):
            raise FileNotFoundError(f"Missing training split: {path}")
        path = root
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {split} image folder: {path}")
    return datasets.ImageFolder(path, transform=transform)


def cache_training_data(config):
    dataset = load_dataset(config)
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    labels = torch.tensor(dataset.targets, dtype=torch.long)
    digest = hashlib.sha256()
    digest.update(images.numpy().tobytes())
    digest.update(labels.numpy().tobytes())
    identity = {"classes": list(dataset.classes), "count": len(dataset),
                "sha256": digest.hexdigest(), "resolution": config.resolution}
    return images.to(config.cache_device), labels.to(config.cache_device), identity


class ReferenceBank:
    def __init__(self, classes, capacity):
        if min(classes, capacity) < 1:
            raise ValueError("Bank classes and capacity must be positive")
        self.ids = torch.full((classes, capacity), -1, dtype=torch.long)
        self.flips = torch.zeros((classes, capacity), dtype=torch.bool)
        self.ptr = torch.zeros(classes, dtype=torch.long)
        self.count = torch.zeros_like(self.ptr)

    def add(self, ids, labels, flips):
        capacity = self.ids.shape[1]
        for label in labels.unique().tolist():
            selected = torch.where(labels == label)[0]
            size = selected.numel()
            positions = (self.ptr[label] + torch.arange(max(0, size - capacity), size)) % capacity
            selected = selected[-capacity:]
            self.ids[label, positions] = ids[selected]
            self.flips[label, positions] = flips[selected]
            self.ptr[label] = (self.ptr[label] + size) % capacity
            self.count[label] = min(capacity, self.count[label].item() + size)

    def sample(self, labels, count):
        indices, flips = [], []
        for label in labels.tolist():
            valid = self.count[label].item()
            if count and valid == 0:
                raise RuntimeError("Cannot sample an empty reference class")
            selected = (torch.randperm(valid)[:count] if valid >= count else torch.randint(valid, (count,)))
            indices.append(self.ids[label, selected])
            flips.append(self.flips[label, selected])
        return torch.stack(indices), torch.stack(flips)

    def state_dict(self):
        return {name: getattr(self, name).clone() for name in ("ids", "flips", "ptr", "count")}

    def load_state_dict(self, state):
        for name, value in state.items():
            getattr(self, name).copy_(value.cpu())


def reference_images(images, bank, labels, count, device):
    ids, flips = bank.sample(labels, count)
    real = images[ids.flatten().to(images.device)].to(device)
    flips = flips.flatten().to(device).reshape(-1, 1, 1, 1)
    return torch.where(flips, real.flip(-1), real)
