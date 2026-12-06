"""No information leak: known latent frames never depend on the frames to generate."""

import pytest
import torch

from echo.encoders import build_autoencoder
from echo.model import Echo, EchoConfig, condition_latents, frame_mask, known_frames, latent_context, predict, task_mask

SMALL = {"token_dim": 8, "init_dim": 8, "max_dim": 16, "num_groups": 4}


def autoencoders():
    regular = build_autoencoder({"type": "regular", "compressor": {
        **SMALL, "layers": ["compress_space", "residual", "compress_time"]}}, channels=2, image_size=[16, 16])
    points = build_autoencoder({"type": "irregular", "grid": {"size": [8, 8], "hidden_dim": 4},
                                "compressor": {**SMALL, "layers": ["compress_space", "compress_time"]}},
                               channels=2, coord_bounds=([0.0, 0.0], [1.0, 1.0]))
    return {"regular": regular.eval(), "irregular": points.eval()}


@pytest.mark.parametrize("kind", ["regular", "irregular"])
@pytest.mark.parametrize("task", ["forecast", "backward", "interpolation"])
def test_known_latents_ignore_generated_frames(kind, task):
    torch.manual_seed(0)
    ae = autoencoders()[kind]
    u = torch.randn(2, 8, 16, 16, 2)                                         # 8 frames -> 4 latent frames
    coords = torch.stack(torch.meshgrid(torch.linspace(0, 1, 16), torch.linspace(0, 1, 16), indexing="ij"), -1)
    coords = coords.expand(2, 8, 16, 16, 2)
    mask = task_mask(task, 2, 4, context=1, step=2)
    generated = frame_mask(mask, 8, ae.time_factor)[0].bool()
    v = u.clone()
    v[:, generated] = torch.randn_like(v[:, generated])                      # other frames to generate
    known = ~mask[0].bool()
    z_u, z_v = condition_latents(ae, u, coords, mask), condition_latents(ae, v, coords, mask)
    assert torch.allclose(z_u[:, known], z_v[:, known], atol=1e-5)
    # without masked encoding, the causal encoder leaks later frames into the known frames that follow them
    if task != "forecast":
        assert not torch.allclose(ae.encode(u, coords)[:, known], ae.encode(v, coords)[:, known], atol=1e-3)


def test_predict_keeps_known_frames_and_rolls_out():
    torch.manual_seed(0)
    ae = autoencoders()["regular"]
    net = Echo(EchoConfig(latent_dim=8, embed_dim=32, depth=1, num_heads=2)).eval()
    u = torch.randn(2, 8, 16, 16, 2)
    for task in ("backward", "interpolation", "generation"):
        mask = task_mask(task, 2, 4, context=1, step=2)
        u_pred, z_pred, z = predict(net, ae, u, None, None, mask, window=4, steps=2)
        assert u_pred.shape == u.shape
        assert torch.equal(z_pred[:, ~mask[0].bool()], z[:, ~mask[0].bool()].float())
    u_long = torch.randn(2, 16, 16, 16, 2)                                   # 8 latent frames > window of 4
    u_pred, _, _ = predict(net, ae, u_long, None, None, task_mask("forecast", 2, 8, context=2), window=4, steps=2)
    assert u_pred.shape == u_long.shape
    with pytest.raises(ValueError):
        predict(net, ae, u_long, None, None, task_mask("backward", 2, 8, context=2), window=4, steps=2)


@pytest.mark.parametrize("layers", [["compress_space", "compress_time"], ["compress_space", "compress_time", "compress_time"]])
def test_latent_context_matches_the_receptive_field(layers):
    """latent_context keeps exactly the latents that see only the given frames (forecast) or are decoded only into
    them (backward), for time compressions 2 and 4."""
    ae = build_autoencoder({"type": "regular", "compressor": {"init_dim": 8, "max_dim": 16, "token_dim": 4, "num_groups": 4,
                                                              "layers": layers}}, channels=1, image_size=[8, 8]).eval()
    T, f = 16, ae.time_factor
    L = ae.latent_shape(T)[0]
    u = torch.randn(1, T, 8, 8, 1)
    with torch.no_grad():
        z = ae.encode(u, None)
        for known in range(1, T - f + 1):
            c = latent_context("forecast", known, T, L, f)
            v = u.clone()
            v[:, known:] += 1.0                                          # change every frame that is not given
            assert torch.allclose(ae.encode(v, None)[:, :c], z[:, :c], atol=1e-6)
            used = known_frames("forecast", c, T, L, f)                  # given frames the latents can use
            assert used <= known < used + f
            w = u.clone()
            w[:, used - 1] += 1.0                                        # the last of them is used
            assert not torch.allclose(ae.encode(w, None)[:, c - 1], z[:, c - 1], atol=1e-6)
        zr = torch.randn_like(z)
        y = ae.decode(zr, None, num_frames=T)
        for known in range(f, T):
            c = latent_context("backward", known, T, L, f)
            w = zr.clone()
            w[:, L - c:] += 1.0                                          # known latents only change given frames
            changed = (ae.decode(w, None, num_frames=T) - y).flatten(2).abs().amax(-1)[0] > 1e-6
            assert not changed[:T - known].any()
