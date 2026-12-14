from torch import nn


def patchify(images, patch_size):
    batch, channels, height, width = images.shape
    if patch_size < 1 or height % patch_size or width % patch_size:
        raise ValueError("Image height and width must be divisible by patch_size")
    gh, gw = height // patch_size, width // patch_size
    return images.reshape(batch, channels, gh, patch_size, gw, patch_size).permute(
        0, 2, 4, 3, 5, 1
    ).reshape(batch, gh * gw, patch_size * patch_size * channels)


class PatchEmbedding(nn.Module):
    def __init__(self, channels=3, patch_size=2, hidden_size=384):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Linear(channels * patch_size * patch_size, hidden_size)
        nn.init.xavier_uniform_(self.patch_embed.weight)
        nn.init.zeros_(self.patch_embed.bias)

    def forward(self, noise):
        patches = patchify(noise, self.patch_size)
        return self.patch_embed(patches)
