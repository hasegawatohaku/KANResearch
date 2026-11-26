import torch
import torch.nn as nn

from common.utils import set_seed
from common.layers.kanele import KANELEKALayer, ChunkedKANELEConv2dLayer

# ============================================================
# CONVOLUTION FACTORIES
# ============================================================

def make_cnn_conv():
    def conv(in_channels, out_channels, kernel_size, stride, padding, first_layer=False):
        return nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )

    return conv


def make_kanele_conv(grid_size, spline_order, kanele):
    """
    KANELE KAonv layers. As in models/extractors.py of the repository:
    the first layer quantizes the input image with `input_range`, all other
    layers read and write `hidden_range`.
    """

    def conv(in_channels, out_channels, kernel_size, stride, padding, first_layer=False):
        layer = ChunkedKANELEConv2dLayer(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            grid_size=grid_size,
            spline_order=spline_order,
            bits=kanele["bits"],
            in_range=(kanele["input_range"] if first_layer else kanele["hidden_range"]),
            out_range=kanele["hidden_range"],
            table_frac_bits=kanele["table_frac_bits"]
        )
        layer.output_chunk = kanele["output_chunk"]
        return layer

    return conv


# ============================================================
# RESNET-34
# ============================================================

class BasicBlock(nn.Module):
    def __init__(self, conv, in_channels, out_channels, stride, shortcut_kernel_size,
                 bn=True, relu=True):
        super().__init__()

        # bn=False / relu=False: BatchNorm / ReLU are replaced by Identity; without both,
        # the block contains only convolutions and the residual addition.
        def norm():
            return nn.BatchNorm2d(out_channels) if bn else nn.Identity()

        self.conv1 = conv(in_channels, out_channels, 3, stride, 1)
        self.bn1 = norm()
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

        self.conv2 = conv(out_channels, out_channels, 3, 1, 1)
        self.bn2 = norm()

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                conv(in_channels, out_channels, shortcut_kernel_size, stride, 0),
                norm()
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        return self.relu(out + identity)


class ResNet34Features(nn.Module):
    """Stem + 4 stages of BasicBlocks + global average pooling -> [B, C]."""

    def __init__(self, conv, in_channels, resnet, bn=True, relu=True):
        super().__init__()

        stem = resnet["stem_channels"]

        self.conv1 = conv(
            in_channels,
            stem,
            resnet["stem_kernel_size"],
            resnet["stem_stride"],
            resnet["stem_padding"],
            first_layer=True
        )
        self.bn1 = nn.BatchNorm2d(stem) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()
        self.maxpool = nn.MaxPool2d(
            kernel_size=resnet["maxpool_kernel_size"],
            stride=resnet["maxpool_stride"],
            padding=resnet["maxpool_padding"]
        )

        stages = []
        current = stem

        for i, (blocks, channels) in enumerate(zip(resnet["blocks"], resnet["channels"])):
            stride = 1 if i == 0 else 2
            layers = []

            for j in range(blocks):
                layers.append(
                    BasicBlock(
                        conv,
                        current,
                        channels,
                        stride if j == 0 else 1,
                        resnet["shortcut_kernel_size"],
                        bn,
                        relu
                    )
                )
                current = channels

            stages.append(nn.Sequential(*layers))

        self.stages = nn.Sequential(*stages)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.avgpool(self.stages(x))
        return torch.flatten(x, 1)


def init_weights(model, zero_init_residual):
    # nn.Conv2d only: the KANELE layers initialize themselves.
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    if zero_init_residual:
        for module in model.modules():
            if isinstance(module, BasicBlock) and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)


class ResNet34(nn.Module):
    """Pure CNN baseline: Conv2d + BatchNorm + ReLU, Linear classifier."""

    def __init__(self, in_channels, num_classes, resnet):
        super().__init__()

        self.features = ResNet34Features(make_cnn_conv(), in_channels, resnet)
        self.classifier = nn.Linear(resnet["channels"][-1], num_classes)

        init_weights(self, resnet["zero_init_residual"])

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet34_KANELE(nn.Module):
    """
    ResNet-34 whose convolutions are KANELE KAonv layers (SaKAN + GFS) and
    whose classifier is a KANELE KA layer. MaxPool and the skip connections
    stay. bn=True / relu=True keep BatchNorm / ReLU; with both False the only
    nonlinearity is inside the KANELE layers.
    """

    def __init__(self, in_channels, num_classes, resnet, grid_size, spline_order, kanele,
                 bn=True, relu=True):
        super().__init__()

        self.features = ResNet34Features(
            make_kanele_conv(grid_size, spline_order, kanele),
            in_channels,
            resnet,
            bn, relu
        )

        # Hidden range at the input, logit range at the output.
        self.classifier = KANELEKALayer(
            n_in=resnet["channels"][-1],
            n_out=num_classes,
            grid_size=grid_size,
            spline_order=spline_order,
            bits=kanele["bits"],
            in_range=kanele["hidden_range"],
            out_range=kanele["output_range"],
            table_frac_bits=kanele["table_frac_bits"]
        )

        init_weights(self, resnet["zero_init_residual"])

    def forward(self, x):
        return self.classifier(self.features(x))


def seeded(seed, model_class, *args):
    set_seed(seed)
    return model_class(*args)


def build_models(seed,
                 in_channels,
                 model,
                 grid_size,
                 spline_order
):
    model_specs = [
        # (
        #     "ResNet-34 + KANELE + SaKAN + GFS",
        #     lambda: seeded(
        #         seed,
        #         ResNet34_KANELE,
        #         in_channels,
        #         model["num_classes"],
        #         model,
        #         grid_size,
        #         spline_order,
        #         model["kanele"]
        #     )
        # ),
        (
            "ResNet-34 + KANELE (no BN/ReLU)",
            lambda: seeded(
                seed,
                ResNet34_KANELE,
                in_channels,
                model["num_classes"],
                model,
                grid_size,
                spline_order,
                model["kanele"],
                False,
                False
            )
        ),
        (
            "ResNet-34",
            lambda: seeded(
                seed,
                ResNet34,
                in_channels,
                model["num_classes"],
                model
            )
        )
    ]

    return model_specs