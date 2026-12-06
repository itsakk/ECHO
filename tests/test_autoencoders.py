"""Shapes, gradients and exactness of the convolutional compressor."""

import torch
import torch.nn.functional as F

from echo.encoders import build_autoencoder
from echo.encoders.layers import CausalConv, Conv4d


def test_regular_autoencoder_2d():
    ae = build_autoencoder({"type": "regular", "compressor": {
        "token_dim": 8, "init_dim": 8, "max_dim": 16, "num_groups": 4,
        "layers": ["compress_space", "residual", "compress_space", "compress_time"]}}, channels=3, image_size=[16, 16])
    u = torch.randn(2, 8, 16, 16, 3)
    z = ae.encode(u)
    assert z.shape == (2, *ae.latent_shape(8), 8) == (2, 4, 4, 4, 8)
    assert ae.decode(z, num_frames=8).shape == u.shape
    ae(u).square().mean().backward()


def test_regular_autoencoder_3d():
    ae = build_autoencoder({"type": "regular", "compressor": {
        "token_dim": 8, "init_dim": 8, "max_dim": 16, "num_groups": 4, "pad_mode": "circular",
        "layers": ["compress_space", "residual", "compress_time"]}}, channels=2, image_size=[8, 8, 8])
    u = torch.randn(2, 4, 8, 8, 8, 2)
    z = ae.encode(u)
    assert z.shape == (2, *ae.latent_shape(4), 8) == (2, 2, 4, 4, 4, 8)
    assert ae.decode(z, num_frames=4).shape == u.shape
    ae(u).square().mean().backward()


def test_conv4d_matches_sum_of_3d_convolutions():
    conv = Conv4d(3, 5, (3, 3, 3, 3))
    x = torch.randn(2, 3, 6, 5, 6, 7)
    ref = torch.stack([
        sum(F.conv3d(x[:, :, t + i], conv.weight[:, :, i]) for i in range(3)) + conv.bias.view(1, -1, 1, 1, 1)
        for t in range(4)], dim=2)
    assert torch.allclose(conv(x), ref, atol=1e-5)


def test_time_stacked_causal_conv_matches_conv3d():
    conv = CausalConv(5, 3, 3, pad_mode="circular", time_stacked=True)
    x = torch.randn(2, 5, 4, 6, 7, requires_grad=True)
    stacked = conv(x)
    (gx,) = torch.autograd.grad(stacked.square().sum(), x)
    conv.time_stacked = False
    plain = conv(x)
    assert torch.allclose(stacked, plain, atol=1e-5)
    assert torch.allclose(gx, torch.autograd.grad(plain.square().sum(), x)[0], atol=1e-4)
