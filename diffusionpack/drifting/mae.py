import math

import torch
from torch import nn
from torch.nn import functional as F


def group_norm(channels):
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def patch_input(images, patch_size):
    b, c, h, w = images.shape
    if h % patch_size or w % patch_size:
        raise ValueError("Image dimensions must be divisible by input_patch_size.")
    return images.reshape(b, c, h // patch_size, patch_size, w // patch_size, patch_size).permute(
        0, 3, 5, 1, 2, 4
    ).reshape(b, patch_size * patch_size * c, h // patch_size, w // patch_size)


def unpatch_input(patches, patch_size):
    b, d, h, w = patches.shape
    if d % (patch_size * patch_size):
        raise ValueError("Patch channels must be divisible by input_patch_size squared.")
    return patches.reshape(b, patch_size, patch_size, d // (patch_size * patch_size), h, w).permute(
        0, 3, 4, 1, 5, 2
    ).reshape(b, d // (patch_size * patch_size), h * patch_size, w * patch_size)


class BasicBlock(nn.Module):
    def __init__(self, input_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channels, 3, stride, 1, bias=False)
        self.norm1 = group_norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = group_norm(channels)
        self.shortcut = nn.Identity() if input_channels == channels and stride == 1 else nn.Sequential(
            nn.Conv2d(input_channels, channels, 1, stride, bias=False), group_norm(channels)
        )

    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(h)) + self.shortcut(x))


class ConvGNReLU(nn.Sequential):
    def __init__(self, input_channels, channels):
        super().__init__(
            nn.Conv2d(input_channels, channels, 3, padding=1, bias=False),
            group_norm(channels),
            nn.ReLU(),
        )


class UpBlock(nn.Module):
    def __init__(self, input_channels, skip_channels, channels):
        super().__init__()
        self.concat_norm = group_norm(input_channels + skip_channels)
        self.proj = ConvGNReLU(input_channels + skip_channels, channels)
        self.refine = ConvGNReLU(channels, channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.concat_norm(torch.cat((x, skip), dim=1))
        return self.refine(self.proj(x))


class ResNetMAE(nn.Module):
    def __init__(self, channels=64, layers=(3, 4, 6, 3), input_patch_size=1, classes=10):
        super().__init__()
        if channels < 1 or len(layers) != 4 or min(layers) < 1 or input_patch_size < 1:
            raise ValueError("MAE needs positive width, four nonempty stages, and a positive input patch.")
        self.input_patch_size = input_patch_size
        self.stem = ConvGNReLU(3 * input_patch_size ** 2, channels)
        self.stages = nn.ModuleList()
        self.stage_norms = nn.ModuleList()
        input_channels = channels
        for i, count in enumerate(layers):
            output_channels = channels * 2 ** i
            self.stages.append(nn.ModuleList([
                BasicBlock(input_channels, output_channels, 2 if i else 1),
                *[BasicBlock(output_channels, output_channels) for _ in range(count - 1)],
            ]))
            self.stage_norms.append(group_norm(output_channels))
            input_channels = output_channels

        self.bridge = ConvGNReLU(8 * channels, 8 * channels)
        self.up43 = UpBlock(8 * channels, 4 * channels, 4 * channels)
        self.up32 = UpBlock(4 * channels, 2 * channels, 2 * channels)
        self.up21 = UpBlock(2 * channels, channels, channels)
        self.up10 = UpBlock(channels, channels, channels)
        self.output = nn.Conv2d(channels, 3 * input_patch_size ** 2, 1)
        self.classifier = nn.Linear(8 * channels, classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                fan_in = module.weight[0].numel()
                std = 1 / math.sqrt(fan_in) / 0.8796256610342398
                nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _encode(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("MAE expects RGB images [B,3,H,W].")
        x = self.stem(patch_input(images, self.input_patch_size))
        maps = {"conv1": x}
        blocks = {}
        for i, (stage, norm) in enumerate(zip(self.stages, self.stage_norms), start=1):
            for j, block in enumerate(stage, start=1):
                x = block(x)
                if j % 2 == 0:
                    blocks[f"layer{i}_blk{j}"] = x
            x = norm(x)
            maps[f"layer{i}"] = x
        return {**maps, **blocks}

    def features(self, images):
        maps = self._encode(images)
        return [maps[f"layer{i}"] for i in range(1, 5)]

    def forward(self, images, return_logits=False):
        maps = self._encode(images)
        x = self.bridge(maps["layer4"])
        x = self.up43(x, maps["layer3"])
        x = self.up32(x, maps["layer2"])
        x = self.up21(x, maps["layer1"])
        x = self.up10(x, maps["conv1"])
        reconstruction = unpatch_input(self.output(x), self.input_patch_size)
        if return_logits:
            return reconstruction, self.classifier(maps["layer4"].mean(dim=(2, 3)))
        return reconstruction

    def activations(self, images, statistics=True):
        maps = self._encode(images)
        patched = patch_input(images, self.input_patch_size)
        features = {
            "global": images.permute(0, 2, 3, 1).reshape(images.shape[0], 1, -1),
            "norm_x": (patched.float().square().mean(dim=(2, 3)) + 1e-6).sqrt().unsqueeze(1),
        }
        for name, feature in maps.items():
            b, c, h, w = feature.shape
            feature = feature.permute(0, 2, 3, 1).float()
            features[name] = feature.reshape(b, h * w, c)
            if not statistics:
                continue
            mean = feature.mean(dim=(1, 2), keepdim=True)
            features[f"{name}_mean"] = mean.reshape(b, 1, c)
            features[f"{name}_std"] = ((feature - mean).square().mean(dim=(1, 2)) + 1e-6).sqrt().unsqueeze(1)
            for size in (2, 4):
                if h % size or w % size:
                    continue
                patches = feature.reshape(b, h // size, size, w // size, size, c).permute(
                    0, 1, 3, 2, 4, 5
                ).reshape(b, h // size * (w // size), size * size, c)
                mean = patches.mean(dim=2, keepdim=True)
                features[f"{name}_mean_{size}"] = mean.squeeze(2)
                features[f"{name}_std_{size}"] = ((patches - mean).square().mean(dim=2) + 1e-6).sqrt()
        return features
