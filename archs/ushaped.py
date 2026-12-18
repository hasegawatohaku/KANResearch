import torch
import torch.nn as nn
import torch.nn.functional as F

from common.layers.sakan import SaKANConv2dLayer
from common.layers.kanele import KANELEConv2dLayer

from models.blocks import SaKANPixelBlock, KANELEPixelBlock

# ============================================================
# LAYER FACTORIES
# ============================================================
# A factory decides which concrete layer is used for the three kinds of
# layers of the U-shaped network:
#
#   conv(in, out)   3x3 spatial layer   (KAonv  | Conv2d + SiLU)
#   pixel(in, out)  pixel-wise layer    (KA     | KA | Conv2d 1x1 + SiLU)
#   head(in, out)   1x1 output layer    (KAonv  | Conv2d)
#
# The blocks (KAonvBlock, KABlock) and the network (UShapedNet) are written
# once and are shared by all models; models differ only in the factory.
# No normalization layer (BatchNorm / LayerNorm) is used anywhere.

class _KAFactory:
    """KAonv / KA layers (SaKAN). grad_free=True gives Grad-Free Spline."""

    def __init__(self, grid_size, spline_order, grad_free):
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grad_free = grad_free

    def conv(self, in_channels, out_channels, first=False):
        return SaKANConv2dLayer(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            grad_free=self.grad_free
        )

    def pixel(self, in_channels, out_channels):
        # One KA layer applied to every spatial location (tokenization:
        # [B,C,H,W] -> [B*H*W,C] -> KA -> [B,C_out,H,W]).
        return SaKANPixelBlock(
            [in_channels, out_channels],
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            grad_free=self.grad_free
        )

    def head(self, in_channels, out_channels):
        return SaKANConv2dLayer(
            in_channels,
            out_channels,
            kernel_size=1,
            padding=0,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            grad_free=self.grad_free
        )

class _CNNConvFactory(_KAFactory):
    """
    Ordinary 3x3 convolutions (Conv2d + SiLU) and 1x1 Conv2d output.
    The pixel-wise layers stay Grad-Free KA layers, so with an empty
    ka_widths (no KA-Block) the model contains no KA layer at all and
    is identical to the CNN baseline.
    """

    def __init__(self, grid_size, spline_order):
        super().__init__(grid_size, spline_order, grad_free=True)

    def conv(self, in_channels, out_channels, first=False):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.SiLU()
        )

    def head(self, in_channels, out_channels):
        return nn.Conv2d(in_channels, out_channels, kernel_size=1)

class _CNNFactory(_CNNConvFactory):
    """Pure CNN: Conv2d + SiLU for 3x3 layers, Conv2d 1x1 + SiLU pixel-wise."""

    def pixel(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.SiLU()
        )

class _KANELEFactory:
    """
    KANELÉ layers: quantized inputs, connection masks, integer tables.
    The very first layer of the network reads the image (`input_range`);
    all other layers use `qrange`; the 1x1 output layer uses `output_range`.
    """

    def __init__(self,
        grid_size,
        spline_order,
        bits,
        input_range,
        qrange,
        output_range,
        table_frac_bits
    ):
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.bits = bits
        self.input_range = input_range
        self.qrange = qrange
        self.output_range = output_range
        self.table_frac_bits = table_frac_bits

    def conv(self, in_channels, out_channels, first=False):
        return KANELEConv2dLayer(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            bits=self.bits,
            in_range=(self.input_range if first else self.qrange),
            out_range=self.qrange,
            table_frac_bits=self.table_frac_bits
        )

    def pixel(self, in_channels, out_channels):
        return KANELEPixelBlock(
            [in_channels, out_channels],
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            bits=self.bits,
            qrange=self.qrange,
            table_frac_bits=self.table_frac_bits
        )

    def head(self, in_channels, out_channels):
        return KANELEConv2dLayer(
            in_channels,
            out_channels,
            kernel_size=1,
            padding=0,
            grid_size=self.grid_size,
            spline_order=self.spline_order,
            bits=self.bits,
            in_range=self.qrange,
            out_range=self.output_range,
            table_frac_bits=self.table_frac_bits
        )

# ============================================================
# BLOCKS (as in ALL U-KAN [4], Fig. 4, but without normalization)
# ============================================================

class KAonvBlock(nn.Module):
    """
    KAonv-Block: two consecutive 3x3 KAonv layers.

        KAonv(in -> out) -> KAonv(out -> out)

    In [4] every KAonv layer is followed by BatchNorm + ReLU; here both
    are removed (the spline already is a learnable nonlinearity).
    With the CNN factory every layer is Conv2d + SiLU.
    """

    def __init__(self, factory, in_channels, out_channels, first=False):
        super().__init__()

        self.layers = nn.Sequential(
            factory.conv(in_channels, out_channels, first=first),
            factory.conv(out_channels, out_channels)
        )

    def forward(self, x):
        return self.layers(x)

class KABlock(nn.Module):
    """
    KA-Block: spatial KAonv layers alternating with pixel-wise KA layers
    (tokenized KA block of [4], without LayerNorm).

        KAonv(in -> out) -> KA(out -> out) -> KAonv(out -> out) -> KA(out -> out)

    The KA layer works on tokens: every spatial position is one token with
    `out` features ([B,C,H,W] -> [B*H*W,C] -> KA -> [B,C,H,W]).
    """

    def __init__(self, factory, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            factory.pixel(in_channels, out_channels),
            factory.conv(out_channels, out_channels),

            factory.pixel(out_channels, out_channels),
            factory.conv(out_channels, out_channels),

            factory.pixel(out_channels, out_channels),
            factory.conv(out_channels, out_channels)
        )

    def forward(self, x):
        return self.layers(x)

# ============================================================
# U-SHAPED NETWORK
# ============================================================

class UShapedEncoder(nn.Module):
    """
    One KAonv-Block per entry of `channels`. Max pooling is applied after
    the blocks whose indices are in `pools`. Returns (x, skips): the final
    feature map and the outputs of all blocks before pooling.
    """

    def __init__(self, factory, in_channels, channels, pools):
        super().__init__()

        self.pools = pools
        self.blocks = nn.ModuleList()

        for i, out_channels in enumerate(channels):
            self.blocks.append(
                KAonvBlock(factory, in_channels, out_channels, first=(i == 0))
            )
            in_channels = out_channels

    def forward(self, x):
        skips = []

        for i, block in enumerate(self.blocks):
            x = block(x)
            skips.append(x)

            if i in self.pools:
                x = F.max_pool2d(x, 2)

        return x, skips

class UShapedDecoder(nn.Module):
    """
    For every pooled block, in reverse order: bilinear upsampling to the
    size of its skip, concatenation with the skip, one KAonv-Block.
    """

    def __init__(self, factory, channels, pools, in_channels):
        super().__init__()

        self.pools = pools
        self.blocks = nn.ModuleList()

        for pool_idx in reversed(self.pools):
            skip_channels = channels[pool_idx]

            self.blocks.append(
                KAonvBlock(factory, in_channels + skip_channels, skip_channels)
            )
            in_channels = skip_channels

    def forward(self, x, skips):
        for block, pool_idx in zip(self.blocks, reversed(self.pools)):
            skip = skips[pool_idx]

            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            x = torch.cat([x, skip], dim=1)

            x = block(x)

        return x

class UShapedNet(nn.Module):
    """
    encoder (KAonv-Blocks) -> bottleneck (KA-Blocks) -> decoder
    (KAonv-Blocks) -> 1x1 output layer.

    ka_widths: output widths of the KA-Blocks of the bottleneck; one
    KA-Block per entry, bottleneck widths are [channels[-1]] + ka_widths.
    With ka_widths = [] the bottleneck is empty (identity).
    """

    def __init__(self, factory, ka_widths, in_channels, out_channels, channels, pools):
        super().__init__()

        bottleneck_widths = [channels[-1]] + list(ka_widths)

        self.encoder = UShapedEncoder(factory, in_channels, channels, pools)

        self.bottleneck = nn.Sequential(
            *[
                KABlock(factory, bottleneck_widths[i], bottleneck_widths[i + 1])
                for i in range(len(bottleneck_widths) - 1)
            ]
        )

        self.decoder = UShapedDecoder(
            factory,
            channels,
            pools,
            in_channels=bottleneck_widths[-1]
        )

        self.output = factory.head(channels[0], out_channels)

    def forward(self, x):
        x, skips = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x, skips)
        return self.output(x)

# ============================================================
# MODELS
# ============================================================

class ALLUKAN_GFS(UShapedNet):
    """ALL U-KAN-style U-Net with Grad-Free Spline, without normalization."""

    def __init__(self,
        ka_widths,
        in_channels,
        out_channels,
        channels,
        pools,
        grid_size,
        spline_order
    ):
        super().__init__(
            _KAFactory(grid_size, spline_order, grad_free=True),
            ka_widths,
            in_channels,
            out_channels,
            channels,
            pools
        )

class ALLUKAN_FULL_GRAD(UShapedNet):
    """ALL U-KAN-style U-Net without Grad-Free Spline, without normalization."""

    def __init__(self,
        ka_widths,
        in_channels,
        out_channels,
        channels,
        pools,
        grid_size,
        spline_order
    ):
        super().__init__(
            _KAFactory(grid_size, spline_order, grad_free=False),
            ka_widths,
            in_channels,
            out_channels,
            channels,
            pools
        )

class ALLUKAN_CNN_CONV(UShapedNet):
    """
    Modified ALL U-KAN + GFS: every KAonv layer (3x3 and output) is replaced
    with an ordinary convolution; the pixel-wise layers of the KA-Blocks
    remain Grad-Free KA layers. With ka_widths = [] the model contains no
    KA layer and has the same architecture as CNN.
    """

    def __init__(self,
        ka_widths,
        in_channels,
        out_channels,
        channels,
        pools,
        grid_size,
        spline_order
    ):
        super().__init__(
            _CNNConvFactory(grid_size, spline_order),
            ka_widths,
            in_channels,
            out_channels,
            channels,
            pools
        )

class ALLUKAN_KANELE(UShapedNet):
    """
    ALL U-KAN + GFS with KANELÉ quantization-aware training, connection
    pruning and integer LUT inference.

    Architecture, parameter layout and creation order of layers are
    identical to ALLUKAN_GFS; built from the same random state, both
    models receive the same initial weights.
    """

    def __init__(self,
        ka_widths,
        in_channels,
        out_channels,
        channels,
        pools,
        grid_size,
        spline_order,
        bits=8,
        input_range=(0.0, 1.0),
        qrange=(-16, 16),
        output_range=(-16, 16),
        table_frac_bits=4
    ):
        super().__init__(
            _KANELEFactory(
                grid_size,
                spline_order,
                bits,
                input_range,
                qrange,
                output_range,
                table_frac_bits
            ),
            ka_widths,
            in_channels,
            out_channels,
            channels,
            pools
        )

class CNN(UShapedNet):
    """
    Conventional U-Net baseline without normalization, with the same block
    structure as ALL U-KAN: KAonv-Block -> double Conv2d + SiLU, KA-Block ->
    Conv2d 3x3 + SiLU, Conv2d 1x1 + SiLU (twice). With ka_widths = [] the
    bottleneck is empty.
    """

    def __init__(self, in_channels, out_channels, channels, pools, ka_widths=()):
        super().__init__(
            _CNNFactory(grid_size=None, spline_order=None),
            ka_widths,
            in_channels,
            out_channels,
            channels,
            pools
        )

# Models are constructed one at a time in the RUN section.
# This is important for the Full-Gradient model because its spline computation can require substantially more memory.
def build_models(widths, 
                 in_channels, 
                 out_channels, 
                 encoder_channels, 
                 pools, 
                 grid_size, 
                 spline_order,
                 bits,
                 input_range,
                 qrange,
                 output_range,
                 table_frac_bits
):
    return [
        ("ALL U-KAN + GFS", lambda: ALLUKAN_GFS(widths,
                                                in_channels, 
                                                out_channels, 
                                                encoder_channels, 
                                                pools, 
                                                grid_size, 
                                                spline_order), False),
        ("ALL U-KAN + FULL GRAD", lambda: ALLUKAN_FULL_GRAD(widths,
                                                            in_channels, 
                                                            out_channels, 
                                                            encoder_channels, 
                                                            pools, 
                                                            grid_size, 
                                                            spline_order), False),
        ("ALL U-KAN + KANELE (QAT)", lambda: ALLUKAN_KANELE(widths,
                                                            in_channels,
                                                            out_channels,
                                                            encoder_channels,
                                                            pools,
                                                            grid_size,
                                                            spline_order,
                                                            bits,
                                                            input_range,
                                                            qrange,
                                                            output_range,
                                                            table_frac_bits), True),
        ("CNN", lambda: CNN(in_channels, 
                            out_channels, 
                            encoder_channels, 
                            pools,
                            widths), False)
    ]
