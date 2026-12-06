"""ContConv layers: exact sums, gradients, chunking, density independence, point sets and spherical grids."""

import math

import torch

import echo.encoders.contconv as contconv
from echo.encoders import build_autoencoder
from echo.encoders.contconv import GridConfig, GridMaker, _Stencil


def irregular_autoencoder(channels=2, **grid):
    grid = {"size": [8, 8], "hidden_dim": 4, "coord_min": 0.0, "coord_max": 1.0, "periodic": True, **grid}
    return build_autoencoder({"type": "irregular", "grid": grid, "compressor": {
        "token_dim": 8, "init_dim": 8, "max_dim": 16, "num_groups": 4, "layers": ["compress_space", "compress_time"]}},
        channels=channels)


def test_stencil_partition_of_unity():
    st = _Stencil([16, 12], [0.0, 0.0], [1.0, 2.0], [True, False], stencil=4)
    pos = torch.rand(100, 2) + torch.tensor([0.0, 0.5])                     # away from the walls in y
    index, delta, w = st(pos)
    assert index.shape == w.shape == (100, 16) and delta.shape == (100, 16, 2)
    assert torch.allclose(w.sum(-1), torch.full((100,), 4.0), atol=1e-5)   # (stencil / 2) ** 2
    assert index.min() >= 0 and index.max() < 16 * 12 and delta.abs().max() <= 2


def test_irregular_autoencoder_2d_3d_and_point_sets():
    torch.manual_seed(0)
    ae = irregular_autoencoder(periodic=[True, False])
    u, coords = torch.randn(2, 4, 50, 2), torch.rand(2, 4, 50, 2)
    z = ae.encode(u, coords)
    assert z.shape == (2, 2, 4, 4, 8)
    out = ae.decode(z, coords[:, :, :30])
    assert out.shape == (2, 4, 30, 2)
    out.square().mean().backward()
    # per-sample point sets give the same result as encoding each sample alone
    joint = ae.grid.encode(u, coords)
    alone = torch.cat([ae.grid.encode(u[i:i + 1], coords[i:i + 1]) for i in range(2)])
    assert torch.allclose(joint, alone, atol=1e-5)
    # a 3D internal grid gives a 3D compressor
    ae3 = build_autoencoder({"type": "irregular", "grid": {"size": [8, 8, 8], "hidden_dim": 4, "coord_min": 0.0,
                                                           "coord_max": 1.0},
                             "compressor": {"token_dim": 8, "init_dim": 8, "max_dim": 16, "num_groups": 4,
                                            "layers": ["compress_space", "compress_time"]}}, channels=1)
    u3, c3 = torch.randn(1, 2, 300, 1), torch.rand(1, 2, 300, 3)
    assert ae3(u3, c3).shape == u3.shape


def test_sums_and_gradients_match_direct_computation():
    """Encoder sums, decoder outputs and their gradients equal the direct sums over each point's stencil
    (2 point sets, 2 input channels, repeated stencil nodes on the clamped non-periodic axis)."""
    torch.manual_seed(0)
    gm = GridMaker(GridConfig(size=(6, 5), hidden_dim=3, channels=2, coord_min=0.0, coord_max=1.0,
                              periodic=[True, False], checkpoint=False))
    enc, dec = gm.encoder, gm.decoder
    pos = torch.rand(2, 30, 2)                                               # (P, n, d)
    index, delta, w = enc.stencil(pos)

    def check(got, ref, inputs):
        assert torch.allclose(got, ref, atol=1e-5)
        weights = torch.randn_like(ref)
        params = list(gm.parameters()) + inputs
        g1 = torch.autograd.grad((got * weights).sum(), params, allow_unused=True, retain_graph=True)
        g2 = torch.autograd.grad((ref * weights).sum(), params, allow_unused=True)
        for a, b in zip(g1, g2):
            assert (a is None) == (b is None) and (a is None or torch.allclose(a, b, atol=1e-4))

    x = torch.randn(2, 4, 30, 2, requires_grad=True)                         # (P, G, n, C)
    num, _ = enc._chunk(pos, x)
    k = enc.kernel(delta) * w[..., None, None]                               # (P, n, S, C_in, C_out)
    contrib = torch.einsum("pnsco,pgnc->pnsgo", k, x)
    ref = torch.stack([torch.zeros(30, 4, 3).index_add(0, index[p].reshape(-1), contrib[p].reshape(-1, 4, 3))
                       for p in range(2)])
    check(num.view(3, 2, 30, 4).permute(1, 2, 3, 0), ref, [x])

    feats = torch.randn(2, 4, 30, 3, requires_grad=True)                     # (P, G, Q, C_in)
    out = dec._chunk(pos, feats.permute(3, 0, 2, 1).reshape(-1, 4)).view(2, 30, 2, 4).permute(0, 3, 1, 2)
    kd = dec.kernel(delta) * (w / w.sum(-1, keepdim=True))[..., None, None]
    gathered = torch.stack([feats[p][:, index[p]] for p in range(2)])        # (P, G, m, S, C_in)
    check(out, torch.einsum("pmsco,pgmsc->pgmo", kd, gathered), [feats])


def test_checkpointing_and_chunking_are_exact(monkeypatch):
    torch.manual_seed(0)
    cfg = GridConfig(size=(8, 8), hidden_dim=4, channels=2, coord_min=0.0, coord_max=1.0, checkpoint=False)
    plain = GridMaker(cfg)
    ckpt = GridMaker(GridConfig(**{**cfg.__dict__, "checkpoint": True}))
    ckpt.load_state_dict(plain.state_dict())
    u, c = torch.randn(2, 3, 200, 2), torch.rand(1, 3, 200, 2).expand(2, -1, -1, -1)
    results = []
    for gm, chunk in ((plain, 2 ** 26), (ckpt, 2 ** 26), (ckpt, 500)):     # 500: many small chunks
        monkeypatch.setattr(contconv, "_ELEMENTS_PER_CHUNK", chunk)
        gm.zero_grad()
        out = gm.decode(gm.encode(u, c), c)
        out.square().sum().backward()
        results.append((out.detach(), [p.grad.clone() for p in gm.parameters()]))
    for out, grads in results[1:]:
        assert torch.allclose(out, results[0][0], atol=1e-5)
        assert all(torch.allclose(g, g0, atol=1e-4) for g, g0 in zip(grads, results[0][1]))


def test_encoder_does_not_depend_on_point_count():
    torch.manual_seed(0)
    gm = GridMaker(GridConfig(size=(16, 16), hidden_dim=4, channels=1, coord_min=0.0, coord_max=1.0)).eval()
    field = lambda c: torch.sin(2 * math.pi * c[..., :1]) * torch.cos(2 * math.pi * c[..., 1:])  # noqa: E731
    grids = []
    for n in (20_000, 80_000, 320_000):                                      # 80, 300 and 1250 points per cell
        c = torch.rand(1, 1, n, 2)
        grids.append(gm.encode(field(c), c))
    assert (grids[1] - grids[0]).abs().max() < 0.05 and (grids[2] - grids[1]).abs().max() < 0.05
    # very sparse input: push-pull leaves no node without information
    c = torch.rand(1, 1, 12, 2)
    num, den = gm.encoder._chunk(c[:, 0], field(c).view(1, 1, 12, 1))
    assert (den == 0).any()
    filled = gm.encoder._push_pull(num.view(1, 4, 16, 16), den.view(1, 1, 16, 16))
    assert (filled.abs().sum(1) > 0).all()


def test_spherical_grid():
    torch.manual_seed(0)
    gm = GridMaker(GridConfig(size=(16, 32), hidden_dim=4, channels=1, grid_type="spherical"))
    xyz = torch.nn.functional.normalize(torch.randn(1, 2, 2000, 3), dim=-1)
    u = xyz[..., 2:]                                                         # a smooth field: z
    feats = gm.encode(u, xyz)
    assert feats.shape == (1, 2, 16, 32, 4) and torch.isfinite(feats).all()
    assert gm.decode(feats, xyz).shape == u.shape
    # longitude is periodic: two points on either side of the date line share 3 of their 4 longitudes
    lat = torch.zeros(2)
    lon = torch.tensor([math.pi - 1e-3, -math.pi + 1e-3])
    pts = torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], -1).view(1, 1, 2, 3)
    index = gm.encoder.stencil(gm._points(pts)[0])[0][0]
    assert len(set(index[0].tolist()) & set(index[1].tolist())) == 3 * 4
