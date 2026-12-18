import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.bspaline import make_knots, bspline_basis


class SaKANFastConv2dLayer(nn.Module):
    """
    Mathematically the same layer as SaKANConv2dLayer (same parameters `u`, `v`,
    same initialization, state_dicts are interchangeable), but without F.unfold.

    The spline term of SaKANConv2dLayer is the mean over a patch of C*k*k values of
    sum_s v[o,s] * B_s(x). The mean does not depend on the output channel, so it is
    computed first, on the feature map:

        B(x): [B,C,H,W,S] -> mean over C -> [B,S,H,W] -> avg_pool(k, stride) -> [B,S,H,W']

    and only then mixed with `v` by a 1x1 convolution. The [B,L,P,S] tensor (P = C*k*k)
    never appears, so memory and time of the spline branch drop by about k*k times.
    The SiLU branch is an ordinary convolution of SiLU(x) with `u`.

    groups = G (default 1 = exactly SaKANConv2dLayer). With G > 1 the input channels are split into
    G groups, the spline basis is averaged inside each group (and the window) separately, and the
    G*S features are mixed by v [O, G*S]. The spline term is then a sum over groups (not a mean), so
    it keeps more variance and can tell the channel groups apart. G is reduced to gcd(C, G) per layer,
    so G >= C means "one spline feature per input channel".

    The input is padded with zeros BEFORE the basis is evaluated (as unfold does):
    B(0) is not zero, so padded positions must contribute B(0) to the mean.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        grid_size=5,
        spline_order=3,
        grad_free=True,
        use_spline=True,
        groups=1
    ):
        super().__init__()

        self.use_spline = use_spline
        # Effective number of channel groups of the spline term (must divide in_channels).
        self.groups = math.gcd(in_channels, groups)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.grad_free = grad_free
        self.spline_order = spline_order

        n_spline = grid_size + spline_order

        # use_spline=False: control layer, only the SiLU convolution (no `v`, no spline).
        if use_spline:
            self.v = nn.Parameter(0.02 * torch.randn(out_channels, self.groups * n_spline))

        self.u = nn.Parameter(torch.empty(out_channels, in_channels * kernel_size * kernel_size))
        nn.init.xavier_uniform_(self.u)

        self.register_buffer("knots", make_knots(grid_size, spline_order))

    def spline_features(self, x):
        # [B,C,H,W] -> [B,G*S,H',W'] : patch-mean of the spline basis, separately for each channel group.
        padded = F.pad(x, (self.padding,) * 4)

        def features():
            basis = bspline_basis(padded, self.knots, self.spline_order)  # [B,C,H,W,S]
            b, c, h, w, n = basis.shape
            basis = basis.view(b, self.groups, c // self.groups, h, w, n).sum(dim=2)  # [B,G,H,W,S]
            basis = basis.permute(0, 1, 4, 2, 3).reshape(b, self.groups * n, h, w)      # [B,G*S,H,W]
            return F.avg_pool2d(basis, self.kernel_size, stride=self.stride)

        if self.grad_free:
            # GFS: the basis is not differentiated, so no autograd graph is stored for it.
            with torch.no_grad():
                return features()

        return features()

    def forward(self, x):
        weight = self.u.view(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        base = F.conv2d(F.silu(x), weight, stride=self.stride, padding=self.padding)

        if not self.use_spline:
            return base

        pooled = self.spline_features(x)
        spline = F.conv2d(pooled, self.v.view(self.out_channels, -1, 1, 1))

        return spline + base
