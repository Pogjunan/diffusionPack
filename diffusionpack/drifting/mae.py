import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    def __init__(self, input_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channels, 3, stride, 1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.shortcut = nn.Identity() if input_channels == channels and stride == 1 else nn.Sequential(
            nn.Conv2d(input_channels, channels, 1, stride, bias=False), nn.GroupNorm(8, channels)
        )

    def forward(self, x):
        return F.relu(self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x))))) + self.shortcut(x))


class ResNetMAE(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        c = channels
        self.stem = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.GroupNorm(8, c), nn.ReLU())
        self.stage1 = nn.Sequential(BasicBlock(c, c), BasicBlock(c, c))
        self.stage2 = nn.Sequential(BasicBlock(c, 2 * c, 2), BasicBlock(2 * c, 2 * c))
        self.stage3 = nn.Sequential(BasicBlock(2 * c, 4 * c, 2), BasicBlock(4 * c, 4 * c))
        self.stage4 = nn.Sequential(BasicBlock(4 * c, 8 * c, 2), BasicBlock(8 * c, 8 * c))
        self.up3 = nn.Conv2d(12 * c, 4 * c, 3, padding=1)
        self.up2 = nn.Conv2d(6 * c, 2 * c, 3, padding=1)
        self.up1 = nn.Conv2d(3 * c, c, 3, padding=1)
        self.output = nn.Conv2d(c, 3, 1)

    def features(self, x):
        h1 = self.stage1(self.stem(x))
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        h4 = self.stage4(h3)
        return [h1, h2, h3, h4]

    def forward(self, masked):
        a, b, c, d = self.features(masked)
        h = F.relu(self.up3(torch.cat((F.interpolate(d, size=c.shape[-2:], mode="nearest"), c), dim=1)))
        h = F.relu(self.up2(torch.cat((F.interpolate(h, size=b.shape[-2:], mode="nearest"), b), dim=1)))
        h = F.relu(self.up1(torch.cat((F.interpolate(h, size=a.shape[-2:], mode="nearest"), a), dim=1)))
        return self.output(h)
