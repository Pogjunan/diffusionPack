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
        dataset = datasets.Imagenette(root, split=split, size="320px", download=True,
                                     transform=transform)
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
    device = torch.device(config.cache_device)
    return images.to(device), labels.to(device), identity
