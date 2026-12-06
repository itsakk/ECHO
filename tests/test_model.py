"""ECHO transformer and flow matching: loss, sampling, rollout, batch independence and task masks."""

import pytest
import torch

from echo.model import Echo, EchoConfig, flow_matching_loss, mixed_mask, rollout, sample, task_mask


def tiny_echo(num_params=0, num_axes=3):
    return Echo(EchoConfig(latent_dim=8, num_params=num_params, embed_dim=64, depth=2, num_heads=4, num_axes=num_axes))


def test_loss_sampling_rollout():
    net = tiny_echo(num_params=2)
    z, params = torch.randn(3, 5, 4, 4, 8), torch.randn(3, 2)
    loss = flow_matching_loss(net, z, mixed_mask(["forecast", "random"], 3, 5, context=2, ratio=0.5), params)
    loss.backward()
    assert torch.isfinite(loss)
    out = sample(net, z, task_mask("forecast", 3, 5, context=2), params, steps=3)
    assert torch.equal(out[:, :2], z[:, :2])                                 # known frames are kept exactly
    traj = rollout(net, z[:, :2], num_frames=9, window=5, params=params, steps=2)
    assert traj.shape == (3, 9, 4, 4, 8) and torch.equal(traj[:, :2], z[:, :2])


def test_3d_latents():
    net = tiny_echo(num_axes=4)
    assert net.cfg.axes_dim == (4, 4, 4, 4)
    z = torch.randn(2, 2, 4, 4, 4, 8)
    flow_matching_loss(net, z, task_mask("forecast", 2, 2)).backward()
    assert torch.equal(sample(net, z, task_mask("forecast", 2, 2), steps=2)[:, :1], z[:, :1])


def test_batch_independence():
    """Each sample's output only depends on its own input."""
    net = tiny_echo(num_params=1).eval()
    z, t, p = torch.randn(4, 3, 4, 4, 8), torch.rand(4), torch.randn(4, 1)
    full = net(z, t, p)
    single = torch.cat([net(z[i:i + 1], t[i:i + 1], p[i:i + 1]) for i in range(4)])
    assert torch.allclose(full, single, atol=1e-5)


def test_task_masks():
    """1 = generated, 0 = known."""
    rows = {task: task_mask(task, 1, 7, context=2, step=3)[0].tolist() for task in
            ("forecast", "backward", "interpolation", "generation")}
    assert rows == {"forecast": [0, 0, 1, 1, 1, 1, 1], "backward": [1, 1, 1, 1, 1, 0, 0],
                    "interpolation": [0, 1, 1, 0, 1, 1, 0], "generation": [1] * 7}
    random = task_mask("random", 1000, 3, ratio=0.1)
    assert (random.sum(1) >= 1).all()                       # always something to generate (else the loss is 0 / 0)
    mixed = mixed_mask(["forecast", "backward"], 64, 7, context=2)
    assert ((mixed[:, :2] == 0).all(1) | (mixed[:, -2:] == 0).all(1)).all()
    with pytest.raises(ValueError):
        task_mask("interpolation", 1, 2, step=2)            # nothing left to generate
    with pytest.raises(ValueError):
        task_mask("forecast", 1, 4, context=4)


def test_rmsce():
    """Calibrated ensemble (truth drawn like the members) -> small RMSCE; overconfident ensemble -> large."""
    from echo.utils import rmsce
    torch.manual_seed(0)
    target = torch.randn(4, 20000)
    assert rmsce(torch.randn(9, 4, 20000), target).max() < 0.02
    assert rmsce(0.1 * torch.randn(9, 4, 20000), target).min() > 0.15


def test_generation_metrics_do_not_depend_on_sample_counts():
    """Ten copies of the data (an ensemble of identical members) match the data exactly."""
    from echo.evaluate import Statistics, generation_metrics
    data = torch.randn(4, 3, 16, 16, 2)
    gen, ref = Statistics(), Statistics()
    for _ in range(10):
        gen.add(data)
    ref.add(data)
    m = generation_metrics(gen, ref)
    assert abs(m["mean_error"]) < 1e-6 and abs(m["std_ratio"] - 1) < 1e-6 and m["spectrum_log_error"] < 1e-6
