"""One-stage fruit detector with a custom MobileNetV2-style CNN and FCOS head."""

from torch import Tensor, nn
from torchvision.models.detection.fcos import FCOS, FCOSHead


def _conv(in_channels: int, out_channels: int, kernel: int, stride: int = 1, *, depthwise: bool = False):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            stride,
            padding=kernel // 2,
            groups=in_channels if depthwise else 1,
            bias=False,
        ),
        nn.GroupNorm(8, out_channels),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    """Expand, filter each channel separately, then project without an activation."""

    def __init__(self, inputs: int, outputs: int, stride: int, expansion: int = 4):
        super().__init__()
        hidden = expansion * inputs
        self.branch = nn.Sequential(
            _conv(inputs, hidden, 1),
            _conv(hidden, hidden, 3, stride, depthwise=True),
            nn.Conv2d(hidden, outputs, 1, bias=False),
            nn.GroupNorm(8, outputs),
        )
        self.skip = stride == 1 and inputs == outputs

    def forward(self, x: Tensor) -> Tensor:
        y = self.branch(x)
        return x + y if self.skip else y


class MobileBackbone(nn.Module):
    """Four feature maps at strides 4, 8, 16 and 32, including a fine grid for small fruit."""

    out_channels_by_stage = [32, 48, 96, 192]

    def __init__(self):
        super().__init__()
        self.stem = _conv(3, 24, 3, stride=2)
        inputs = 24
        for level, (outputs, depth) in enumerate(zip(self.out_channels_by_stage, (2, 3, 4, 3), strict=True), 1):
            self.add_module(
                f"layer{level}",
                nn.Sequential(
                    InvertedResidual(inputs, outputs, stride=2),
                    *(InvertedResidual(outputs, outputs, stride=1) for _ in range(depth - 1)),
                ),
            )
            inputs = outputs

    def forward(self, x: Tensor) -> Tensor:
        x = self.layer1(self.stem(x))
        return self.layer4(self.layer3(self.layer2(x)))


def _tower(channels: int) -> nn.Sequential:
    """Three depthwise + pointwise blocks, shared across pyramid resolutions."""
    return nn.Sequential(
        *(nn.Sequential(_conv(channels, channels, 3, depthwise=True), _conv(channels, channels, 1)) for _ in range(3))
    )


class MobileFruitHead(FCOSHead):
    """Independent lightweight towers with TorchVision's FCOS predictors and losses."""

    def __init__(self, channels: int, fruits: int):
        super().__init__(channels, num_anchors=1, num_classes=fruits, num_convs=0)
        self.classification_head.conv = _tower(channels)
        self.regression_head.conv = _tower(channels)
        # Start with nonzero distances on every side of the point, before FCOS's ReLU.
        nn.init.constant_(self.regression_head.bbox_reg.bias, 3.0)


class MobileFruitFCOS(FCOS):
    """Keep the public detector vocabulary 1..K while FCOS scores only K foreground classes."""

    def forward(self, images, targets=None):
        if self.training and targets is not None:
            targets = [{**target, "labels": target["labels"] - 1} for target in targets]
        result = super().forward(images, targets)
        if not self.training:
            for prediction in result:
                prediction["labels"] += 1
        return result
