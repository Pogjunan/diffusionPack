from dataclasses import dataclass


@dataclass
class DriftingConfig:
    dataset: str = "cifar10"
    data_root: str = "data"
    resolution: int = 32
    output: str = "runs/drifting_cifar32"
    mae_output: str = "runs/drifting_mae"
    mae_steps: int = 10000
    train_steps: int = 30000
    mae_batch_size: int = 32
    class_groups: int = 2
    samples_per_class: int = 8
    hidden_size: int = 192
    depth: int = 4
    heads: int = 6
    patch_size: int = 2
    mae_channels: int = 32
    temperatures: tuple = (0.02, 0.05, 0.2)
    learning_rate: float = 2e-4
    seed: int = 42
    sample_count: int = 16
    resume: bool = True
