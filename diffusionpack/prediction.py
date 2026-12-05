import torch

from .restore import restore_loss, restore_sample


def prediction_loss(model, future, history):
    if getattr(model, "output_parameterization", "epsilon") == "v":
        future = future.to(torch.promote_types(future.dtype, torch.float32))
        history = history.to(torch.promote_types(history.dtype, torch.float32))
    return restore_loss(model, future, history)


def prediction_sample(model, history, *, progress=False, sampler="ddpm",
                      sampling_steps=None, eta=0.0):
    if getattr(model, "output_parameterization", "epsilon") == "v":
        history = history.to(torch.promote_types(history.dtype, torch.float32))
    return restore_sample(model, history, clip_denoised=False, progress=progress,
                          sampler=sampler, sampling_steps=sampling_steps, eta=eta)
