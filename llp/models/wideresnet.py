"""Pre-activation Wide ResNet."""
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, activate_shortcut=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels, momentum=0.001)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=0.001)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.act = nn.LeakyReLU(0.1)
        self.activate_shortcut = activate_shortcut
        self.shortcut = nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)

    def forward(self, x):
        out = self.act(self.bn1(x))
        shortcut = self.shortcut(out if self.activate_shortcut else x)
        out = self.conv2(self.act(self.bn2(self.conv1(out))))
        return shortcut + out


class WideResNet(nn.Module):
    def __init__(self, num_classes, depth=28, width=2, in_channels=3):
        super().__init__()
        blocks = (depth - 4) // 6
        channels = [16, 16 * width, 32 * width, 64 * width]
        self.conv1 = nn.Conv2d(in_channels, channels[0], 3, padding=1, bias=False)
        layers = []
        for i in range(3):
            for j in range(blocks):
                layers.append(BasicBlock(channels[i] if j == 0 else channels[i + 1], channels[i + 1],
                                         stride=2 if i > 0 and j == 0 else 1,
                                         activate_shortcut=i == 0 and j == 0))
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels[3], momentum=0.001)
        self.act = nn.LeakyReLU(0.1)
        self.classifier = nn.Linear(channels[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        out = self.act(self.bn(self.blocks(self.conv1(x))))
        return self.classifier(out.mean(dim=(2, 3)))
