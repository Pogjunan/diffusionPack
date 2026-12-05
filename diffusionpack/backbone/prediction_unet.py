import torch

from .restore_unet import RestoreUNet


class PredictionUNet(RestoreUNet):
    def __init__(self, history_steps=5, map_channels=1, future_steps=1,
                 output_parameterization="epsilon", **settings):
        if output_parameterization not in ("epsilon", "v"):
            raise ValueError("output_parameterization must be epsilon or v")
        if any(type(n) is not int or n < 1 for n in (history_steps, future_steps, map_channels)):
            raise ValueError("History, future and channels must be positive integers")
        super().__init__(
            target_channels=future_steps * map_channels,
            condition_channels=history_steps * map_channels,
            **settings,
        )
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.map_channels = map_channels
        self.output_parameterization = output_parameterization

    def forward(self, noisy_future, gamma, history):
        prediction = super().forward(noisy_future, gamma, history)
        if self.output_parameterization == "v":
            gamma = gamma.to(device=noisy_future.device,
                             dtype=torch.promote_types(noisy_future.dtype, torch.float32)).reshape(-1, 1, 1, 1)
            return (1 - gamma).sqrt() * noisy_future + gamma.sqrt() * prediction
        return prediction
