# diffusionPack

## Abstract

diffusionPack is a PyTorch package for developing and studying diffusion-based generative models. It implements Denoising Diffusion Probabilistic Models (DDPM) and DDIM sampling, and aims to provide reusable implementations for unconditional and conditional generation, reducing the need to rebuild baselines for each research project. A small [Drifting Models](https://arxiv.org/abs/2602.04770) baseline is also included.

## Implementation Principles

The implementations follow original research papers and the released code where available. The project covers DDPM and DDIM, conditional restoration and prediction, and Drifting Models (plan).

I have verified the current diffusion implementations against these mathematical formulations within the scope of my understanding. I intended as research baselines for conditional generation, time-series generation(etc. forecasting), and the development of new diffusion methods. The priority is implementing the methods described in the original papers.

## Methods and Tasks

### Diffusion Methods

| Method | Description |
| --- | --- |
| DDPM | Markovian Denoising Diffusion Probabilistic Model |
| DDIM | Non-Markovian diffusion with accelerated sampling |

### Tasks

| Task | Purpose | Condition |
| --- | --- | --- |
| Generation | Generate images from Gaussian noise | None |
| Restoration | Recover clean images from degraded images | Degraded images |
| Prediction | Forecast future spatial maps from past observations | Historical maps |

All three tasks support DDPM and DDIM sampling. The SCRD backbone currently uses DDPM only.

*Drifting Models: 32x32 PyTorch baseline (see below).*

The following samples were generated using the light DDPM model on an NVIDIA RTX 3060.

[![Unconditional DDPM Light samples](examples/light/grid.png)](examples/light)

## Installation

Install the package from GitHub to reuse its components in other research projects.

```bash
python -m pip install git+https://github.com/Pogjunan/diffusionPack.git
```

```python
from diffusionpack.backbone.restore_unet import RestoreUNet
from diffusionpack.restore import restore_loss, restore_sample
from diffusionpack.ddim import ddim_sample
```

## Working with the Source

```bash
git clone https://github.com/Pogjunan/diffusionPack.git
cd diffusionPack
```

Install the dependencies listed in [setup.py](setup.py) in your Python environment before running the examples. Edit the shared diffusion schedule in [config.py](diffusionpack/config.py):

```python
num_diff_steps = 1000
beta_start = 0.0001
beta_end = 0.02
```

Keep this schedule unchanged between training and inference. DDIM reuses the trained noise predictor; `sampling_steps` controls inference only.

## Examples

### 1. Unconditional image generation (DDPM)

Put your images in `data/images/train/` and keep `valid/` and `test/` separate for evaluation. To customize image loading or the U-Net, edit [train.py](diffusionpack/main/train.py) (`get_dataset`, `model_settings`) or [ddpm_unet.py](diffusionpack/backbone/ddpm_unet.py).

Set these values in [run.py](run.py):

```python
task = "unconditional"
action = "train"

unconditional_train = TrainConfig(
    dataset="folder", data_root="data/images/train",
    model="light", resolution=32, batch_size=8, epochs=30,
    output="runs/images",
)
unconditional_inference = InferenceConfig(
    checkpoint="runs/images/latest.pt", sampler="ddpm",
    samples=8, output="runs/images/samples.png",
)
```

Run `python run.py` to train, then set `action = "inference"` and run it again to generate images. Use `valid/` and `test/` for separate evaluation; the current training loop does not evaluate them automatically.

### 2. Paired image restoration (DDIM-40)

Prepare matching degraded and clean images in `data/restore/train/condition/` and `data/restore/train/target/`. Use the same folder structure for `valid/` and `test/`. Customize [restore_data.py](diffusionpack/main/restore_data.py) and [restore_unet.py](diffusionpack/backbone/restore_unet.py) if needed.

In [run.py](run.py):

```python
task = "restore"
action = "train"

restore_train = RestoreTrainConfig(
    dataset="paired", condition_dir="data/restore/train/condition",
    target_dir="data/restore/train/target", resolution=128,
    model="light", base_channels=32, batch_size=2,
    epochs=30, output="runs/restore",
)
restore_inference = RestoreInferenceConfig(
    checkpoint="runs/restore/latest.pt",
    condition_path="data/restore/test/condition",
    sampler="ddim", sampling_steps=40, eta=0.0,
    output="runs/restore/images",
)
```

Run `python run.py` with `action = "train"`, then `action = "inference"`. Compare the restored images with `data/restore/test/target/`; use `valid/condition/` and `valid/target/` for validation separately.

## Update

If the dependencies are already installed, update only diffusionPack:

```bash
python -m pip install --upgrade --force-reinstall --no-deps git+https://github.com/Pogjunan/diffusionPack.git
```

For a cloned repository, update the source:

```bash
git pull
```

## References

- **DDPM** — [Paper](https://arxiv.org/abs/2006.11239) · [Diffusion equations in TensorFlow](https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py) · [U-Net](https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py)
- **DDIM** — [Paper](https://arxiv.org/abs/2010.02502) · [Author code](https://github.com/ermongroup/ddim) · [Sampler](diffusionpack/ddim.py)
- **Restoration** — [Palette](https://arxiv.org/abs/2111.05826) · [SR3](https://arxiv.org/abs/2104.07636) · [AdaGN](https://arxiv.org/abs/2105.05233) · [Independent PyTorch implementation](https://github.com/Janspiry/Palette-Image-to-Image-Diffusion-Models)
- **Prediction** — [MCVD](https://arxiv.org/abs/2205.09853) · [v-parameterization](https://arxiv.org/abs/2202.00512)
- **Drifting Models** — [Paper](https://arxiv.org/abs/2602.04770)

### Research Results: SM-Diff and SCRD

**SM-Diff — SSI forecasting.** Representative test predictions from the SM-Diff manuscript:

![SM-Diff forecast comparison with ground truth and AC U-Net at 30, 60, 90, and 120 minutes](examples/sm_diff/Figure2.png)

Ground truth (GT), AC U-Net, `SM-Diff*` (single prediction), and SM-Diff (8-sample ensemble); October 23, 2023 and June 29, 2022.

| Lead | `SM-Diff*` MSE ↓ | `SM-Diff*` FID ↓ | SM-Diff (K=8) MSE ↓ | SM-Diff (K=8) FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| +30 min | 0.0303 | **22.52** | **0.0233** | 51.68 |
| +60 min | 0.0442 | **37.23** | **0.0338** | 97.90 |
| +90 min | 0.0565 | **53.51** | **0.0447** | 129.38 |
| +120 min | 0.0708 | **79.58** | **0.0486** | 174.27 |

Test results from the manuscript (Table I). `SM-Diff*` denotes one prediction with refinement; SM-Diff averages 8 predictions. Ensembling lowers MSE but raises FID relative to single-sample predictions. SM-Diff source code and original SSI data are not released.

**SCRD** ([Li et al., 2024](https://doi.org/10.1109/LGRS.2024.3486112)) — [Source code](diffusionpack/scrd/) (work in progress). Prediction results: **-** · FID: **-**.

## Discussion: Image Resolution

Appendix B of DDPM uses four U-Net resolution levels for 32 × 32 images and six for 256 × 256 images, but does not specify a general rule for arbitrary resolutions. Inspired by this design, I defined the following default depth settings for different input sizes. These are my own settings, rather than exact reproductions of every architecture in the paper.

| Input size | U-Net levels | Feature map sizes along the downsampling path |
| --- | ---: | --- |
| 32 × 32 | 4 | 32 → 16 → 8 → 4 |
| 256 × 256 | 5 | 256 → 128 → 64 → 32 → 16 |
| 512 × 512 | 6 | 512 → 256 → 128 → 64 → 32 → 16 |
| 1024 × 1024 | 7 | 1024 → 512 → 256 → 128 → 64 → 32 → 16 |

The depth and channel widths can be changed using `channel_mult` when constructing the U-Net.

## Drifting Models (32x32 PyTorch research baseline)

This is a small **class-conditional** baseline for [Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770).
It generates 32x32 RGB images in pixel space. Its generator is a small DiT and the
drifting loss is computed with the paper's normalized attraction/repulsion field,
including self-masking, row/column softmax, and multiple temperatures. A
ResNet-style masked autoencoder supplies frozen multiscale features during
generator training. **No diffusion timestep, reverse sampler, or discriminator
is used.**

Edit [run.py](run.py) to use the same [DriftingConfig](diffusionpack/drifting/config.py)
for all three actions:

```python
task = "drifting"
action = "pretrain"  # then "train", then "inference"
drifting_config = DriftingConfig(
    dataset="cifar10", resolution=32, mae_steps=10000,
    train_steps=30000, output="runs/drifting_cifar32",
    mae_output="runs/drifting_mae",
)
```

Run `python run.py` separately for each action. The CIFAR-10 training
split is downloaded under `data/`. Checkpoints are written to
`runs/drifting_mae/latest.pt` and `runs/drifting_cifar32/latest.pt`;
inference saves `runs/drifting_cifar32/samples.png`. For labeled folders,
set `dataset="folder"` and `data_root` to a directory with one subdirectory
per class. Generation is one generator forward per sample; the feature
encoder is needed only for training.

**Reproduction scope.** This is not the paper's ImageNet-256 system:
the DiT and MAE are smaller, and the original paper's full multiscale
feature statistics, classifier fine-tuning, training-time guidance,
VAE-latent mode, and large-scale training protocol are not included.
The default schedule is a starting point, not a validated CIFAR-10
quality result. See [drifting loss](diffusionpack/drifting/loss.py),
[generator](diffusionpack/drifting/dit.py), and
[training code](diffusionpack/drifting/runner.py).
