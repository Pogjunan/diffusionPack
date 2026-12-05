import torch

from . import diffusion
from .restore import restore_loss, restore_sample


def prediction_epsilon(model, noisy, gamma, history):
    """Return epsilon, whether the network directly outputs epsilon or D's v.

    gamma is the cumulative alpha used to create this SAME noisy target.
    Shapes: noisy/output [B, future_steps * map_channels, H, W], gamma [B].
    """
    mode = getattr(model, "output_parameterization", "epsilon")
    if mode not in ("epsilon", "v"):
        raise ValueError("output_parameterization must be epsilon or v")
    output = model(noisy, gamma, history)
    diffusion.check_shape(output, noisy)
    if mode == "epsilon":
        return output
    if gamma.ndim != 1 or gamma.shape[0] != noisy.shape[0]:
        raise ValueError("gamma must have shape [batch_size]")

    # D: eps_hat = sqrt(1 - gamma) * x_t + sqrt(gamma) * v_hat.
    # Keep the transform in FP32 even when the U-Net runs under AMP.
    # Preserve FP64 only when explicitly requested for numerical checks.
    dtype = torch.float64 if noisy.dtype == torch.float64 else torch.float32
    gamma = gamma.to(device=noisy.device, dtype=dtype).reshape(-1, 1, 1, 1)
    return (1 - gamma).sqrt() * noisy.to(dtype) + gamma.sqrt() * output.to(dtype)


class _EpsilonPrediction:
    """Adapt the raw prediction U-Net to the existing epsilon diffusion API."""

    def __init__(self, model):
        self.model = model

    @property
    def target_channels(self):
        return self.model.target_channels

    def __call__(self, noisy, gamma, history):
        return prediction_epsilon(self.model, noisy, gamma, history)


def prediction_loss(model, future, history):
    # restore_loss samples gamma/noise once and compares to that injected noise.
    # D changes only the parameterization: no v target or extra loss weighting.
    if getattr(model, "output_parameterization", "epsilon") == "v":
        if future.dtype in (torch.float16, torch.bfloat16):
            future = future.float()
        if history.dtype in (torch.float16, torch.bfloat16):
            history = history.float()
    return restore_loss(_EpsilonPrediction(model), future, history)


def prediction_sample(model, history, *, progress=False, sampler="ddpm",
                      sampling_steps=None, eta=0.0):
    # restore_sample uses the condition dtype for its initial Gaussian/state.
    if (getattr(model, "output_parameterization", "epsilon") == "v"
            and history.dtype in (torch.float16, torch.bfloat16)):
        history = history.float()
    return restore_sample(_EpsilonPrediction(model), history,
                          clip_denoised=False, progress=progress,
                          sampler=sampler, sampling_steps=sampling_steps, eta=eta)
