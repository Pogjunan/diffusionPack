# diffusionPack

## Abstract

diffusionPack is a PyTorch package for developing and studying diffusion-based generative models. It implements Denoising Diffusion Probabilistic Models (DDPM) and DDIM sampling, and aims to provide reusable implementations for unconditional and conditional generation, reducing the need to rebuild baselines for each research project. A small [Drifting Models](https://arxiv.org/abs/2602.04770) baseline is also included.

## Implementation Principles

The implementations follow original research papers and the released code where available. The project covers DDPM and DDIM, conditional restoration and prediction, and Drifting Models.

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

*Drifting Models: 32x32 / 64x64 PyTorch baseline (see below).*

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

## Drifting Models (32x32 / 64x64)

A class-conditional, pixel-space PyTorch implementation of
[Generative Modeling via Drifting, v3](https://arxiv.org/abs/2602.04770v3).
The implementation follows author code commit
[`45ff033`](https://github.com/lambertae/drifting/tree/45ff03309633a1dbce51c1a89a0291d255026bef).
MAE and DiT are trained from random initialization. Inception is used only for FID.

### Run

Install a CUDA-compatible PyTorch build in your GPU environment first, then:

```bash
python -m pip install -e ".[drifting]"
cd diffusionpack/drifting
python main.py --action check --dataset imagenette
```

`check` uses synthetic inputs for one forward/backward check. It downloads no data,
updates no weights, and reports no generation-quality result.
`python main.py` runs CIFAR-10 at 32x32: MAE pretraining, generator training,
one-pass generation, then clean-FID with 5,000 generated images.

For Imagenette at 64x64:

```bash
python main.py --dataset imagenette
```

The 320px Imagenette archive is downloaded by torchvision under `data/imagenette2-320`.
Images are converted to RGB, resized on the shorter side, center-cropped to 64x64,
and normalized to [-1,1]. Training adds random horizontal flips. Validation has no
random augmentation. Relative CLI paths are resolved from the repository root,
even when `main.py` is run inside `diffusionpack/drifting`.

To reuse the prepared experiment images in `data/imagenette64/train/<class>` and
`data/imagenette64/val/<class>`:

```bash
python main.py --dataset folder --data-root data/imagenette64
```

The default generator output is `runs/drifting_imagenette64_v2` and the MAE output
is `runs/drifting_imagenette64_mae_v2`. CIFAR-10 uses `runs/drifting_cifar32` and
`runs/drifting_cifar32_mae`. Existing v1 checkpoints are incompatible with the new
architecture and are rejected. Use fresh output directories for a new experiment.

Each stage can also be run separately:

```bash
python main.py --dataset imagenette --action pretrain
python main.py --dataset imagenette --action train
python main.py --dataset imagenette --action inference
python main.py --dataset imagenette --action fid --fid-samples 50000
```

For prepared folders, use `--dataset folder --data-root data/imagenette64` in those
commands. `--fid-reference-dir data/imagenette64/val` explicitly selects a reference
folder. `--data-root` can override a checkpoint's old path after moving machines.
`--no-use-ema` evaluates raw weights; `--inference-cfg 1.5` changes the learned CFG
condition while keeping one generator call. `--cache-device cuda` keeps the cached
training images on the GPU instead of CPU. `python main.py --help` lists all options.
The existing root `run.py` entry point also supports `task="drifting"` with these actions.

### Formula to code

For each feature group, generated features have shape `[G,N,D]`, positives `[G,M,D]`,
and optional unconditional negatives `[G,K,D]`. Here `G` includes class and spatial
location. The references are generated samples, unconditional negatives, and positives.
The field uses Euclidean distance, a weighted global distance scale, generated-self
masking, the geometric mean of row/column softmax affinities, and attraction minus
repulsion. Each temperature's field is RMS-normalized before the fields are summed.

The training objective for normalized features is

$$
L_j = \operatorname{mean}\left[
\left(\frac{\phi_j(f_\theta(\epsilon,c,\alpha))}{s_j}
-\operatorname{sg}\left[\frac{\phi_j(f_\theta(\epsilon,c,\alpha))}{s_j}+V_j\right]\right)^2
\right], \qquad L=\sum_j L_j.
$$

`sg` freezes the whole target, including its scale and field. The frozen MAE still
passes gradients to generated images. MAE, reference images and the field are not
used during inference. The loss magnitude is normalized and is not FID or an
unscaled distribution-distance estimate.

| Code | Author implementation | What to inspect |
| --- | --- | --- |
| [loss.py](diffusionpack/drifting/loss.py) | [drift_loss.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/drift_loss.py) | Scale, affinity floor, signs, temperature normalization, detached target |
| [dit.py](diffusionpack/drifting/dit.py) | [models/generator.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/models/generator.py) | Class/style/CFG conditioning, register projection, RMSNorm, 1D RoPE, SwiGLU, patch order |
| [mae.py](diffusionpack/drifting/mae.py) | [models/mae_model.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/models/mae_model.py) | ResNet encoder/decoder and multi-scale feature statistics |
| [runner.py](diffusionpack/drifting/runner.py) | [train.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/train.py), [train_mae.py](https://github.com/lambertae/drifting/blob/45ff03309633a1dbce51c1a89a0291d255026bef/train_mae.py) | Grouped sampling, CFG negative weights, MAE pretraining, EMA and resume |
| [evaluate.py](diffusionpack/drifting/evaluate.py) | This project's evaluation path | Saved architecture, class order, PNG range, reference split and clean-FID |

The MAE feature bank includes the input vector and channel RMS, stem, stage outputs,
every second residual block, location vectors, global mean/std, and 2x2/4x4 patch
mean/std. At the default encoder grid of 32x32 this gives **86 loss terms**.
Pixel space describes the generator output; feature space describes where the loss
is computed. Both are used here. There is no VAE latent stage.

MAE masks blocks of `mae_input_patch_size * mae_mask_patch_size` original pixels.
For 64x64 this is 4x4. The original masked reconstruction loss sums channel errors
per masked patch-grid location; `masked_rgb_mse` logs a separate per-RGB-element MSE.
The last 2,000 MAE steps gradually add classification loss up to weight 0.1.
Set `--mae-finetune-steps 0` for a reconstruction-only ablation.

### Small experiment settings

These are **our reduced settings**, not the paper's ImageNet-256 configuration.

| Setting | CIFAR-10 | Imagenette |
| --- | ---: | ---: |
| Resolution | 32x32 | 64x64 |
| DiT width / depth / heads | 384 / 6 / 6 | 384 / 6 / 6 |
| DiT patch size / spatial tokens | 2 / 256 | 4 / 256 |
| Generator parameters | 17,563,404 | 17,591,088 |
| MAE width / blocks | 64 / (3,4,6,3) | 64 / (3,4,6,3) |
| MAE input patch | 1 | 2 |
| MAE batch / updates | 64 / 20,000 | 64 / 20,000 |
| Classes per generator update | 2 | 2 |
| Generated / positive / unconditional per class | 32 / 64 / 16 | 32 / 64 / 16 |
| Generator updates | 30,000 | 30,000 |
| MAE / generator learning rate | 2e-4 / 2e-4 | 2e-4 / 2e-4 |
| Warmup updates | 1,000 | 1,000 |
| AdamW betas / weight decay / gradient clip | (0.9,0.95) / 0.01 / 2 | (0.9,0.95) / 0.01 / 2 |
| MAE / generator EMA | 0.9995 / 0.999 | 0.9995 / 0.999 |
| Temperatures | 0.02, 0.05, 0.2 | 0.02, 0.05, 0.2 |
| Training CFG | [1,4], density proportional to alpha^-5 | same |

Positive and unconditional images are sampled with replacement from the training
set, rather than from the author's rolling queues. The code uses FP32 eager PyTorch
and center crops plus flips. The released ImageNet system uses larger models,
more training, additional pretrained ConvNeXt-V2 features, stronger augmentation,
and distributed JAX. Those choices are not reproduced here. CUDA Graph, latent
training and pretrained generator weights are not part of this baseline.

### Outputs and interpretation

- `latest.pt`: model, EMA, optimizer, CPU/CUDA RNG, architecture, class order, data
  fingerprint, feature checkpoint hash and step. Repeating the same training command
  resumes it. Changing the training configuration requires a new output directory.
- `metrics.jsonl`: loss, unclipped gradient norm, learning rate, elapsed time and
  feature-wise diagnostics. `summary.json` records parameters, settings and peak GPU memory.
- `samples.png`: preview. Each generation/evaluation uses a fresh image directory.
- `inference.json` / `fid.json`: checkpoint SHA256, raw/EMA choice, CFG, seed, class
  counts, sample count, forward time, PNG time, clipping fraction and FID reference metadata.

FID uses clean-fid 0.1.35 in `clean` mode. Generated classes are balanced. References
are the complete Imagenette validation split or CIFAR-10 test split, resized with
the same deterministic input transform. The reference's original class frequencies
are retained and recorded; these FIDs are not automatically comparable with
ImageNet-256 or benchmarks using CIFAR-10 training statistics. A 5,000-image FID is
an initial diagnostic; use `--fid-samples 50000` for the larger evaluation.

The rewrite has numerical and execution tests, **not a validated generation-quality
result**. The synthetic pipeline test uses a mocked FID only to check argument and
file routing. It is not a measured FID.

Run tests from the repository root. The reviewed environment was PyTorch 2.10.0
on CPU; GPU throughput, full training and real FID remain experiment results to collect.

```bash
python -m pip install pytest
python -m pytest -q
```

Optional tests compare PyTorch outputs and input gradients against actual author
JAX code with identical weights. JAX is not needed for training this package.

```bash
git clone https://github.com/lambertae/drifting.git ../drifting-author
git -C ../drifting-author checkout 45ff03309633a1dbce51c1a89a0291d255026bef
python -m pip install jax==0.8.2 flax==0.12.6 einops
DRIFTING_OFFICIAL_REPO=../drifting-author python -m pytest tests/test_drifting_dit.py tests/test_drifting_mae.py tests/test_drifting_loss.py -q
```

Author code is MIT-licensed; its notice is preserved in
[THIRD_PARTY_LICENSE.txt](diffusionpack/drifting/THIRD_PARTY_LICENSE.txt).
