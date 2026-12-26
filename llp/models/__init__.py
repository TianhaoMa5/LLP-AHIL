from .resnet import ResNet18
from .wideresnet import WideResNet


def build_model(arch, num_classes, in_channels):
    if arch == "resnet18":
        return ResNet18(num_classes, in_channels)
    _, depth, width = arch.split("-")
    return WideResNet(num_classes, int(depth), int(width), in_channels)
