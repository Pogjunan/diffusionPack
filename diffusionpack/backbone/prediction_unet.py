from .restore_unet import RestoreUNet


class PredictionUNet(RestoreUNet):
    """Conditional U-Net with an explicit meaning for its raw output.

    ``v`` selects D's parameterization; prediction_loss still uses epsilon MSE.
    Conversion to epsilon belongs to prediction.py, for both train and sampling.
    """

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
