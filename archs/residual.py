import torch
import torch.nn as nn

from common.utils import set_seed
from common.layers.sakan import SaKANLayer
from common.layers.kan import KALayer
from common.layers.kan_conv import KANConv2dLayer
from common.layers.sakan_fast import SaKANFastConv2dLayer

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




# ============================================================
# KAN-NATIVE RESIDUAL NETWORK (SaKAN + GFS only)
# ============================================================

def make_sakan_conv(grid_size, spline_order, use_spline=True, groups=1):
    def conv(in_channels, out_channels, kernel_size, stride, padding):
        return SaKANFastConv2dLayer(
            in_channels, out_channels, kernel_size, stride, padding,
            grid_size=grid_size, spline_order=spline_order, grad_free=True, use_spline=use_spline, groups=groups
        )

    return conv


def make_kan_conv(grid_size, spline_order, use_checkpoint=False):
    """Original KAN convolution: its own spline for every edge (o, c, kernel position), gradient flows through the spline."""
    def conv(in_channels, out_channels, kernel_size, stride, padding):
        return KANConv2dLayer(
            in_channels, out_channels, kernel_size, stride, padding,
            grid_size=grid_size, spline_order=spline_order, use_checkpoint=use_checkpoint
        )

    return conv


class KANResBlock(nn.Module):
    """
    Pre-activation residual block without ReLU:

        x -> norm -> KAconv3x3 -> norm -> KAconv3x3 -> * gate -> (+ shortcut(x))

    - No ReLU: every KA layer already applies a nonlinearity (SiLU + spline) to its inputs.
    - The norm in front of every KA layer keeps its inputs inside the spline grid [-3, 3]
      (outside of ±6.6 the spline term is exactly zero). The residual stream itself is not normalized.
    - `gate` is a learnable scalar (ReZero / SkipInit): with gate = 0 the block starts as identity.
    - The shortcut, when the shape changes, is a KA convolution (1x1 by default) of the normalized input.
    """

    def __init__(self, conv, in_channels, out_channels, stride, use_norm, zero_init, shortcut_kernel_size=1):
        super().__init__()

        def norm(channels):
            return nn.BatchNorm2d(channels) if use_norm else nn.Identity()

        self.norm1 = norm(in_channels)
        self.conv1 = conv(in_channels, out_channels, 3, stride, 1)
        self.norm2 = norm(out_channels)
        self.conv2 = conv(out_channels, out_channels, 3, 1, 1)

        self.gate = nn.Parameter(torch.zeros(1) if zero_init else torch.ones(1))

        self.shortcut = (
            conv(in_channels, out_channels, shortcut_kernel_size, stride, shortcut_kernel_size // 2)
            if stride != 1 or in_channels != out_channels else None
        )

    def forward(self, x):
        n = self.norm1(x)
        identity = x if self.shortcut is None else self.shortcut(n)

        out = self.conv2(self.norm2(self.conv1(n)))

        return identity + self.gate * out


class KANResNet(nn.Module):
    """
    Stem (KA conv + max-pool) -> 4 stages of KANResBlock -> norm -> global average pool
    -> SaKAN classifier. Input: ImageNet-normalized image.
    """

    def __init__(self, in_channels, num_classes, resnet, grid_size, spline_order, use_spline=True,
                 original_kan=False, use_checkpoint=False):
        super().__init__()

        # original_kan=True: edge-wise KAN convolutions + original KALayer head (no SaKAN averaging, no GFS).
        if original_kan:
            conv = make_kan_conv(grid_size, spline_order, use_checkpoint)
        else:
            conv = make_sakan_conv(grid_size, spline_order, use_spline, resnet.get("spline_groups", 1))
        use_norm = resnet["use_norm"]

        stem = resnet["stem_channels"]

        self.stem = conv(
            in_channels, stem,
            resnet["stem_kernel_size"], resnet["stem_stride"], resnet["stem_padding"]
        )
        self.maxpool = nn.MaxPool2d(
            resnet["maxpool_kernel_size"], resnet["maxpool_stride"], resnet["maxpool_padding"]
        )

        stages = []
        current = stem

        for i, (blocks, channels) in enumerate(zip(resnet["blocks"], resnet["channels"])):
            layers = []

            for j in range(blocks):
                layers.append(KANResBlock(
                    conv, current, channels,
                    2 if (i > 0 and j == 0) else 1,
                    use_norm, resnet["zero_init_residual"], resnet.get("shortcut_kernel_size", 1)
                ))
                current = channels

            stages.append(nn.Sequential(*layers))

        self.stages = nn.Sequential(*stages)
        self.norm = nn.BatchNorm2d(current) if use_norm else nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # Control model (use_spline=False): SiLU + Linear instead of SaKANLayer (= the same without spline).
        if original_kan:
            self.classifier = KALayer(current, num_classes, grid_size, spline_order)
        elif use_spline:
            self.classifier = SaKANLayer(current, num_classes, grid_size, spline_order, grad_free=True)
        else:
            self.classifier = nn.Sequential(nn.SiLU(), nn.Linear(current, num_classes, bias=False))

    def forward(self, x):
        x = self.maxpool(self.stem(x))
        x = self.avgpool(self.norm(self.stages(x)))
        return self.classifier(torch.flatten(x, 1))


def seeded(seed, model_class, *args):
    set_seed(seed)
    return model_class(*args)


def build_models(seed, in_channels, resnet_model, kan_model, grid_size, spline_order, mode="original_kan",
                 use_checkpoint=False):
    """
    ResNet-34 is built from `resnet_model`, every KAN model from its own `kan_model`: the two dictionaries
    hold the full, independent architecture settings (stem, max-pool, blocks, channels, shortcut, norm, ...).

    mode "original_kan": original edge-wise KAN-ResNet vs ResNet-34.
    mode "sakan":        the earlier set (SaKAN + GFS, control without spline, ResNet-34).
    With the same width and depth the original KAN has (grid_size + spline_order + 1) times more
    parameters per layer than ResNet-34.
    """
    resnet34 = (
        "ResNet-34",
        lambda: seeded(seed, ResNet34, in_channels, resnet_model["num_classes"], resnet_model)
    )

    if mode == "sakan":
        return [
            (
                "KAN-ResNet (SaKAN + GFS)",
                lambda: seeded(
                    seed, KANResNet, in_channels, kan_model["num_classes"], kan_model, grid_size, spline_order
                )
            ),
            (
                # Control: the same architecture without any spline (plain Conv2d + SiLU).
                "KAN-ResNet control (no spline)",
                lambda: seeded(
                    seed, KANResNet, in_channels, kan_model["num_classes"], kan_model, grid_size, spline_order, False
                )
            ),
            resnet34,
        ]

    name = (
        "KAN-ResNet (original KAN, blocks " + "-".join(str(b) for b in kan_model["blocks"])
        + ", channels " + "-".join(str(c) for c in kan_model["channels"]) + ")"
    )

    return [
        (
            name,
            lambda: seeded(
                seed, KANResNet, in_channels, kan_model["num_classes"], kan_model, grid_size, spline_order,
                True, True, use_checkpoint
            )
        ),
        resnet34,
    ]