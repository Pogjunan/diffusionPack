import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = 1e-6

    def forward(self, x):
        variance = x.float().square().mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps) * self.weight).to(x.dtype)


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_size // heads
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(hidden_size, hidden_size)
        intermediate_size = (int(2 / 3 * (4 * hidden_size)) + 31) // 32 * 32
        self.mlp_gate = nn.Linear(hidden_size, intermediate_size)
        self.mlp_value = nn.Linear(hidden_size, intermediate_size)
        self.mlp_out = nn.Linear(intermediate_size, hidden_size)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))

        for layer in (self.qkv, self.attn_out, self.mlp_gate, self.mlp_value, self.mlp_out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition):
        b, n, d = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            chunks = self.modulation(condition.float()).to(x.dtype)
        shift1, scale1, gate1, shift2, scale2, gate2 = chunks.chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        q, k, v = self.qkv(h).reshape(b, n, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        half = self.head_dim // 2
        positions = torch.arange(n, device=x.device, dtype=torch.float32)
        frequencies = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        angles = torch.outer(positions, frequencies)[None, None]
        cosine, sine = angles.cos(), angles.sin()
        q = torch.cat((q[..., :half] * cosine - q[..., half:] * sine,
                       q[..., :half] * sine + q[..., half:] * cosine), dim=-1)
        k = torch.cat((k[..., :half] * cosine - k[..., half:] * sine,
                       k[..., :half] * sine + k[..., half:] * cosine), dim=-1)

        with torch.autocast(device_type=x.device.type, enabled=False):
            attention = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        attention = attention.transpose(1, 2).reshape(b, n, d).to(h.dtype)
        x = x + gate1[:, None] * self.attn_out(attention)
        h = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        h = F.silu(self.mlp_gate(h)) * self.mlp_value(h)
        return x + gate2[:, None] * self.mlp_out(h)


class DriftingDiT(nn.Module):
    def __init__(self, resolution=32, classes=10, hidden_size=384, depth=6,
                 heads=6, patch_size=2):
        super().__init__()
        if patch_size < 1 or resolution < 1 or resolution % patch_size:
            raise ValueError("resolution must be divisible by patch_size")
        if hidden_size % 4 or heads < 1 or hidden_size % heads or (hidden_size // heads) % 2:
            raise ValueError("hidden_size must be divisible by 4 and head_dim must be even")
        self.resolution = resolution
        self.patch_size = patch_size
        self.patch_embed = nn.Linear(3 * patch_size * patch_size, hidden_size)
        self.class_embed = nn.Embedding(classes, hidden_size)
        self.style_embed = nn.Parameter(torch.empty(32, 64, hidden_size))
        self.cfg_embedder = nn.Sequential(nn.Linear(256, hidden_size), nn.SiLU(),
                                          nn.Linear(hidden_size, hidden_size))
        self.cfg_norm = RMSNorm(hidden_size)
        self.register_projection = nn.Linear(hidden_size, hidden_size)
        self.register_tokens = nn.Parameter(torch.empty(1, 16, hidden_size))
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, heads) for _ in range(depth)])
        self.norm_out = RMSNorm(hidden_size)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.final_linear = nn.Linear(hidden_size, 3 * patch_size * patch_size)

        size = resolution // patch_size
        y, x = torch.meshgrid(torch.arange(size, dtype=torch.float64),
                              torch.arange(size, dtype=torch.float64), indexing="ij")
        frequencies = 10000 ** (-torch.arange(hidden_size // 4, dtype=torch.float64)
                                / (hidden_size // 4))
        angle_x = x.reshape(-1, 1) * frequencies
        angle_y = y.reshape(-1, 1) * frequencies
        self.position = nn.Parameter(torch.cat((angle_x.sin(), angle_x.cos(),
                                                 angle_y.sin(), angle_y.cos()), dim=-1)[None].float())

        for layer in (self.patch_embed, self.register_projection):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in (self.cfg_embedder[0], self.cfg_embedder[2]):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.class_embed.weight, std=0.02)
        nn.init.normal_(self.style_embed, std=0.02)
        nn.init.normal_(self.register_tokens, std=0.02)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def forward(self, noise, labels, style=None, cfg_scale=None):
        b = noise.size(0)
        if noise.shape[1:] != (3, self.resolution, self.resolution) or labels.shape != (b,):
            raise ValueError("noise and labels must have shapes [B,3,H,W] and [B]")
        if style is None:
            style = torch.randint(64, (b, 32), device=noise.device)
        elif style.shape != (b, 32):
            raise ValueError("style must have shape [B,32]")
        condition = self.class_embed(labels)
        condition = condition + self.style_embed[torch.arange(32, device=noise.device)[None], style].sum(dim=1)
        cfg_scale = torch.as_tensor(1.0 if cfg_scale is None else cfg_scale,
                                    dtype=torch.float32, device=noise.device).expand(b)
        frequencies = torch.exp(-math.log(10000) * torch.arange(
            128, device=noise.device, dtype=torch.float32) / 128)
        angles = cfg_scale[:, None] * frequencies
        cfg = self.cfg_embedder(torch.cat((angles.cos(), angles.sin()), dim=-1))
        condition = condition + 0.02 * self.cfg_norm(cfg)

        p = self.patch_size
        s = self.resolution // p
        h = noise.permute(0, 2, 3, 1).reshape(b, s, p, s, p, 3)
        h = h.permute(0, 1, 3, 2, 4, 5).reshape(b, s * s, p * p * 3)
        h = self.patch_embed(h) + self.position
        registers = self.register_projection(condition)[:, None] + self.register_tokens
        h = torch.cat((registers, h), dim=1)
        for block in self.blocks:
            h = block(h, condition)
        with torch.autocast(device_type=noise.device.type, enabled=False):
            shift, scale = self.final_modulation(condition.float()).to(h.dtype).chunk(2, dim=-1)
        h = self.norm_out(h) * (1 + scale[:, None]) + shift[:, None]
        h = self.final_linear(h)[:, 16:]
        return h.reshape(b, s, s, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(
            b, 3, self.resolution, self.resolution)
