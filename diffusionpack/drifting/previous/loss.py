import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import feature_groups


def drifting_loss(
    generated,
    positive,
    temperatures=(0.02, 0.05, 0.2),
    negative=None,
    negative_weight=None,
    return_info=False,
):
    if generated.ndim != 3 or positive.ndim != 3:
        raise ValueError("Features must have shape [groups, samples, dim]")
    groups, n_gen, dim = generated.shape
    if (
        groups == 0 or dim == 0 or n_gen < 2 or positive.shape[1] == 0
        or groups != positive.shape[0] or dim != positive.shape[2]
    ):
        raise ValueError("Invalid generated and positive shapes")
    if not temperatures or any(t <= 0 or not math.isfinite(t) for t in temperatures):
        raise ValueError("Temperatures must be finite and positive")
    if negative is None:
        if negative_weight is not None:
            raise ValueError("negative_weight requires negative features")
        negative = positive[:, :0]
    if negative.ndim != 3 or negative.shape[0] != groups or negative.shape[2] != dim:
        raise ValueError("Invalid negative feature shape")
    if negative_weight is not None and negative_weight.shape != negative.shape[:2]:
        raise ValueError("negative_weight must have shape [groups, negative samples]")

    with torch.no_grad(), torch.autocast(device_type=generated.device.type, enabled=False):
        old_gen = generated.detach().float()
        reference = torch.cat((old_gen, negative.detach().float(), positive.detach().float()), dim=1)
        if negative_weight is None:
            negative_weight = torch.ones_like(negative[:, :, 0])
        weight = torch.cat((
            torch.ones_like(old_gen[:, :, 0]),
            negative_weight.detach().float(),
            torch.ones_like(positive[:, :, 0], dtype=torch.float32),
        ), dim=1)
        distance_squared = (
            old_gen.square().sum(dim=-1, keepdim=True)
            + reference.square().sum(dim=-1).unsqueeze(1)
            - 2 * torch.bmm(old_gen, reference.transpose(1, 2))
        )
        distance = distance_squared.clamp_min(1e-8).sqrt()
        scale = (distance * weight[:, None, :]).mean() / weight.mean()
        scale_input = (scale / math.sqrt(dim)).clamp_min(1e-3)
        scaled_gen = old_gen / scale_input
        scaled_ref = reference / scale_input
        normalized_distance = distance / scale.clamp_min(1e-3)
        self_mask = torch.eye(n_gen, device=generated.device)
        normalized_distance[:, :, :n_gen] += self_mask * 100

        drift = torch.zeros_like(scaled_gen)
        info = {"scale": scale, "scale_input": scale_input}
        n_neg = n_gen + negative.shape[1]
        for temperature in temperatures:
            logits = -normalized_distance / temperature
            row = F.softmax(logits, dim=-1)
            column = F.softmax(logits, dim=-2)
            affinity = (row * column).clamp_min(1e-6).sqrt()
            affinity = affinity * weight[:, None, :]
            neg, pos = affinity[:, :, :n_neg], affinity[:, :, n_neg:]
            neg_coeff = -neg * pos.sum(dim=-1, keepdim=True)
            pos_coeff = pos * neg.sum(dim=-1, keepdim=True)
            coeff = torch.cat((neg_coeff, pos_coeff), dim=-1)
            force = torch.bmm(coeff, scaled_ref)
            force = force - coeff.sum(dim=-1, keepdim=True) * scaled_gen
            force_squared = force.square().mean()
            info[f"loss_{temperature}"] = force_squared
            drift += force / force_squared.clamp_min(1e-8).sqrt()
        target = scaled_gen + drift
        info["drift_rms"] = drift.square().mean().sqrt()

    loss = (generated.float() / scale_input - target).square().mean()
    return (loss, info) if return_info else loss


def image_loss(mae, generated, positive, negative, cfg_scale, config, details=False):
    groups = cfg_scale.shape[0]
    n_gen = generated.shape[0] // groups
    n_pos = positive.shape[0] // groups
    n_neg = negative.shape[0] // groups
    real = torch.cat((positive.reshape(groups, n_pos, *positive.shape[1:]),
                      negative.reshape(groups, n_neg, *positive.shape[1:])), dim=1)
    with torch.no_grad():
        real_features = mae.activations(real.flatten(0, 1), statistics=config.statistics)
    generated_features = mae.activations(generated, statistics=config.statistics)
    loss = generated.new_zeros((), dtype=torch.float32)
    metrics = {}
    weight = (cfg_scale - 1) * (n_gen - 1) / max(1, n_neg)
    for name, features in generated_features.items():
        locations = features.shape[1]
        fixed = real_features[name].reshape(groups, n_pos + n_neg, locations, -1)
        pos = feature_groups(fixed[:, :n_pos].flatten(0, 1), groups, n_pos)
        neg = feature_groups(fixed[:, n_pos:].flatten(0, 1), groups, n_neg)
        gen = feature_groups(features, groups, n_gen)
        negative_weight = weight.repeat_interleave(locations)[:, None].expand(-1, n_neg)
        term, info = drifting_loss(gen, pos, config.temperatures, neg, negative_weight, return_info=True)
        loss = loss + term
        if details:
            metrics[name] = {"loss": float(term.detach()), "scale": float(info["scale"]),
                             "drift_rms": float(info["drift_rms"])}
    return loss, metrics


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


def conv_gn_relu(input_channels, channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, channels, 3, padding=1, bias=False),
        group_norm(channels),
        nn.ReLU(),
    )


class UpBlock(nn.Module):
    def __init__(self, input_channels, skip_channels, channels):
        super().__init__()
        self.concat_norm = group_norm(input_channels + skip_channels)
        self.proj = conv_gn_relu(input_channels + skip_channels, channels)
        self.refine = conv_gn_relu(channels, channels)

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
        self.stem = conv_gn_relu(3 * input_patch_size ** 2, channels)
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

        self.bridge = conv_gn_relu(8 * channels, 8 * channels)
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
