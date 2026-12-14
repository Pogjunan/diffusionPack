from torch import nn


class MLP(nn.Sequential):
    def __init__(self, noise_dim=32, hidden_size=256, output_dim=2):
        h = hidden_size
        super().__init__(
            nn.Linear(noise_dim, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, output_dim)
        )
