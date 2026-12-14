from dataclasses import dataclass


@dataclass
class DriftingConfig:
    dataset: str = "cifar10"
    data_root: str = "data"
    resolution: int = 32
    output: str = "runs/drifting_cifar32_repro"
    mae_output: str = "runs/drifting_cifar32_mae_repro"
    device: str = "auto"
    cache_device: str = "cpu"
    horizontal_flip: bool = True
    seed: int = 42

    mae_steps: int = 20000
    mae_batch_size: int = 64
    mae_channels: int = 64
    mae_layers: tuple = (3, 4, 6, 3)
    mae_input_patch_size: int = 1
    mae_mask_patch_size: int = 2
    mae_mask_ratio: float = 0.5
    mae_learning_rate: float = 2e-4
    mae_warmup_steps: int = 1000
    mae_ema_decay: float = 0.9995
    mae_finetune_steps: int = 2000
    mae_finetune_warmup: int = 1000
    mae_cls_weight: float = 0.1
    mae_validation_count: int = 1000

    train_steps: int = 30000
    class_groups: int = 2
    samples_per_class: int = 64
    positive_per_class: int = 128
    negative_per_class: int = 32
    reference_batch_size: int = 256
    positive_bank_size: int = 128
    negative_bank_size: int = 1000
    hidden_size: int = 384
    depth: int = 6
    heads: int = 6
    patch_size: int = 2
    statistics: bool = True
    use_convnext: bool = True
    convnext_model: str = "facebook/convnextv2-base-22k-224"
    convnext_revision: str = ""
    feature_batch_size: int = 16
    feature_checkpoint: bool = True
    bf16: bool = True
    temperatures: tuple = (0.02, 0.05, 0.2)
    cfg_min: float = 1.0
    cfg_max: float = 4.0
    cfg_power: float = 5.0
    no_cfg_fraction: float = 0.0
    learning_rate: float = 2e-4
    warmup_steps: int = 3000
    weight_decay: float = 0.01
    beta2: float = 0.95
    grad_clip: float = 2.0
    ema_decay: float = 0.999
    log_every: int = 50
    save_every: int = 1000
    resume: bool = True

    checkpoint: str = ""
    use_ema: bool = True
    inference_cfg: float = 1.0
    sample_count: int = 100
    sample_seed: int = 1276
    sample_batch_size: int = 64
    fid_samples: int = 5000
    fid_reference_dir: str = ""
