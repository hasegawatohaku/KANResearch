import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common.bspaline import make_knots, bspline_basis


class KANConv2dLayer(nn.Module):
    """
    Original (edge-wise) KAN convolution, no SaKAN averaging and no GFS.

    Every edge (output o, input channel c, kernel position (i, j)) has its OWN function

        phi[o,c,i,j](x) = u[o,c,i,j] * silu(x) + sum_s v[o,c,s,i,j] * B_s(x)

    and the output is the sum of phi over all edges of the patch. Gradients flow through
    the B-splines to the input (the spline is NOT detached).

    Implementation (exact, no unfold): the input is expanded into C*(S+1) channels
    [silu(x), B_1(x), ..., B_S(x)] and one ordinary convolution with the weight
    cat([u, v]) of shape [O, C*(S+1), k, k] sums everything (u and v hold the edges).
    Zero padding is applied BEFORE the basis (B(0) != 0), as in SaKANFastConv2dLayer.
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
        use_checkpoint=False,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.n_spline = grid_size + spline_order
        self.use_checkpoint = use_checkpoint

        # u: SiLU branch, one weight per edge (o, c, i, j).
        # v: spline coefficients, one per edge and basis function; input-channel layout is c-major: c*S + s.
        self.u = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.v = nn.Parameter(torch.empty(out_channels, in_channels * self.n_spline, kernel_size, kernel_size))

        self.register_buffer("knots", make_knots(grid_size, spline_order))

        self.reset_parameters()

    def reset_parameters(self):
        c, k = self.in_channels, self.kernel_size

        with torch.no_grad():
            u = torch.empty(self.out_channels, c * k * k)
            nn.init.xavier_uniform_(u)                      # same init as u in SaKAN
            self.u.copy_(u.view(self.out_channels, c, k, k))
            self.v.normal_(0.0, 0.02 / math.sqrt(c * k * k))

    def _expand(self, x):
        p = self.padding
        padded = F.pad(x, (p, p, p, p)) if p > 0 else x

        basis = bspline_basis(padded, self.knots, self.spline_order)        # [B,C,H,W,S]
        b, c, h, w, s = basis.shape
        basis = basis.permute(0, 1, 4, 2, 3).reshape(b, c * s, h, w)        # [B,C*S,H,W]

        return torch.cat([F.silu(padded), basis], dim=1)

    def _forward(self, x):
        weight = torch.cat([self.u, self.v], dim=1)          # [O, C*(S+1), k, k]
        return F.conv2d(self._expand(x), weight, stride=self.stride)

    def forward(self, x):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)

        return self._forward(x)
