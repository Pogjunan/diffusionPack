import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def feature_groups(features, class_groups, samples_per_class):
    if features.ndim != 3 or features.shape[0] != class_groups * samples_per_class:
        raise ValueError("Features must be [classes*samples, locations, channels].")
    _, locations, channels = features.shape
    return features.reshape(class_groups, samples_per_class, locations, channels).permute(
        0, 2, 1, 3
    ).reshape(class_groups * locations, samples_per_class, channels)


class ConvNeXtGRN(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, x):
        norm = (x.square().sum(dim=(1, 2), keepdim=True) + 1e-6).sqrt()
        response = norm / (norm.mean(dim=-1, keepdim=True) + 1e-6)
        return self.weight * (x * response) + self.bias + x


class ConvNeXtFeatures(nn.Module):
    def __init__(self, model_name="facebook/convnextv2-base-22k-224", backbone=None, revision=""):
        super().__init__()
        if backbone is None:
            from transformers import ConvNextV2ForImageClassification
            backbone = ConvNextV2ForImageClassification.from_pretrained(model_name, revision=revision or None).convnextv2
            for stage in backbone.encoder.stages:
                for block in stage.layers:
                    block.grn = ConvNeXtGRN(block.grn)
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.eval().requires_grad_(False)

    def forward(self, images):
        with torch.autocast(device_type=images.device.type, enabled=False):
            x = (images.float() + 1) / 2
            x = (x - self.mean) / self.std
            x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False, antialias=True)
            x = self.backbone.embeddings(x)
            features = {}
            for i, stage in enumerate(self.backbone.encoder.stages):
                x = stage(x)
                h = x.permute(0, 2, 3, 1).float()
                h = (h - h.mean(dim=-1, keepdim=True)) / (h.std(dim=-1, correction=0, keepdim=True) + 1e-3)
                h = h.flatten(1, 2)
                mean = h.mean(dim=1, keepdim=True)
                std = ((h - mean).square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
                if i > 0:
                    features[f"convenxt_stage_{i}"] = h
                features[f"convenxt_stage_{i}_mean"] = mean
                features[f"convenxt_stage_{i}_std"] = std
            features["global_mean"] = self.backbone.layernorm(x.mean(dim=(2, 3))).unsqueeze(1)
            features["global_std"] = std
            return features


class FeatureModel(nn.Module):
    def __init__(self, mae, convnext=None, batch_size=16, recompute=True):
        super().__init__()
        self.mae = mae
        self.convnext = convnext
        self.batch_size = batch_size
        self.recompute = recompute
        self.eval().requires_grad_(False)

    def activations(self, images, statistics=True):
        def extract(x):
            with torch.autocast(device_type=x.device.type, enabled=False):
                result = self.mae.activations(x.float(), statistics=statistics)
                if self.convnext is not None:
                    result.update(self.convnext(x))
                return result

        result = {}
        for chunk in images.split(self.batch_size):
            features = checkpoint(extract, chunk, use_reentrant=False) if self.recompute and chunk.requires_grad and torch.is_grad_enabled() else extract(chunk)
            for name, value in features.items():
                result.setdefault(name, []).append(value)
        return {name: torch.cat(values, dim=0) for name, values in result.items()}
