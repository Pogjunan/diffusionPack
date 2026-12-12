import math

import torch
from torch import nn
from torch.nn import functional as F


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_size // heads
        self.norm1 = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.norm2 = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(hidden_size, hidden_size)
        self.mlp_in = nn.Linear(hidden_size, 8 * hidden_size)
        self.mlp_out = nn.Linear(4 * hidden_size, hidden_size)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition):
        b, n, d = x.shape
        s1, c1, g1, s2, c2, g2 = self.modulation(condition).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + c1[:, None]) + s1[:, None]
        q, k, v = self.qkv(h).reshape(b, n, 3, self.heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        half = self.head_dim // 2
        pos = torch.arange(n, device=x.device, dtype=torch.float32)
        freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        angles = torch.outer(pos, freq)[None, None]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
        q = torch.cat((q[..., :half] * cos - q[..., half:] * sin,
                       q[..., :half] * sin + q[..., half:] * cos), dim=-1)
        k = torch.cat((k[..., :half] * cos - k[..., half:] * sin,
                       k[..., :half] * sin + k[..., half:] * cos), dim=-1)

        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + g1[:, None] * self.attn_out(a)
        h = self.norm2(x) * (1 + c2[:, None]) + s2[:, None]
        u, v = self.mlp_in(h).chunk(2, dim=-1)
        return x + g2[:, None] * self.mlp_out(F.silu(u) * v)


class DriftingDiT(nn.Module):
    def __init__(self, resolution=32, classes=10, hidden_size=192, depth=4,
                 heads=6, patch_size=2):
        super().__init__()
        if hidden_size % heads or (hidden_size // heads) % 2:
            raise ValueError("head_dim must be even")
        self.resolution = resolution
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, hidden_size, patch_size, patch_size)
        self.class_embed = nn.Embedding(classes, hidden_size)
        self.style_embed = nn.Parameter(torch.randn(32, 64, hidden_size) * 0.02)
        self.register_tokens = nn.Parameter(torch.randn(1, 16, hidden_size) * 0.02)
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, heads) for _ in range(depth)])
        self.norm_out = nn.RMSNorm(hidden_size, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.final_linear = nn.Linear(hidden_size, 3 * patch_size * patch_size)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

        size = resolution // patch_size
        if resolution % patch_size or size < 1:
            raise ValueError("resolution must be divisible by patch_size")
        grid = torch.stack(torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij"), dim=-1)
        coord = grid.reshape(-1, 2).float()
        d = hidden_size // 4
        freq = 10000 ** (-torch.arange(d).float() / d)
        angle_y = coord[:, :1] * freq
        angle_x = coord[:, 1:] * freq
        self.register_buffer("position", torch.cat((angle_y.sin(), angle_y.cos(),
                                                      angle_x.sin(), angle_x.cos()), dim=-1)[None])

    def forward(self, noise, labels, style=None):
        b = noise.size(0)
        if style is None:
            style = torch.randint(64, (b, 32), device=noise.device)
        condition = self.class_embed(labels)
        condition = condition + self.style_embed[torch.arange(32, device=noise.device)[None], style].sum(dim=1)
        h = self.patch_embed(noise).flatten(2).transpose(1, 2) + self.position
        h = torch.cat((self.register_tokens.expand(b, -1, -1) + condition[:, None], h), dim=1)
        for block in self.blocks:
            h = block(h, condition)
        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        h = self.norm_out(h[:, 16:]) * (1 + scale[:, None]) + shift[:, None]
        h = self.final_linear(h)
        s = self.resolution // self.patch_size
        p = self.patch_size
        return h.reshape(b, s, s, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, self.resolution, self.resolution)
