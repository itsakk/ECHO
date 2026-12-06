"""End to end on CPU: both training stages for one epoch on a tiny dataset, then evaluation of every task."""

import json
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir

import echo
from echo import evaluate, train_echo, train_encoder

CONFIGS = str(Path(echo.__file__).parent / "configs")

COMMON = ["data.num_frames=8", "loader.batch_size=2", "loader.num_workers=0", "train.epochs=1", "train.compile=false",
          "train.amp=false", "train.warmup_steps=1", "val_batches=1"]


def run(stage, config, overrides):
    with initialize_config_dir(CONFIGS, version_base=None):
        cfg = compose(config, overrides)
    return stage.main.__wrapped__(cfg)


def test_train_autoencoders_echo_and_evaluate(well_root, tmp_path, monkeypatch):
    data = ["data=gray_scott_reaction_diffusion", f"data.root={well_root}", f"out_dir={tmp_path / 'runs'}"]
    small = ["encoder.compressor.init_dim=8", "encoder.compressor.max_dim=16", "encoder.compressor.num_groups=4",
             "encoder.compressor.token_dim=8"]
    # irregular autoencoder on random points, then the regular one used for ECHO
    run(train_encoder, "train_encoder", data + COMMON + small + [
        "encoder=irregular", "encoder.grid.size=[8,8]", "encoder.grid.hidden_dim=4",
        "encoder.compressor.layers=[compress_space,compress_time]", "subsample.in_ratio=[0.2,0.5]",
        "subsample.out_ratio=[0.5,0.5]", "run_name=points"])
    run(train_encoder, "train_encoder", data + COMMON + small + [
        "encoder.compressor.layers=[compress_space,residual,compress_time]", "run_name=grid"])
    ae = tmp_path / "runs/autoencoder/gray_scott_reaction_diffusion/grid/best.pt"
    assert ae.exists() and (ae.parent.parent / "points/best.pt").exists()

    run(train_echo, "train_echo", data + COMMON + [
        f"autoencoder={ae}", "context_frames=1", "interpolation_step=2", "model.embed_dim=32", "model.depth=1",
        "model.num_heads=2", "sampling.steps=2", "run_name=echo", "train.eval_every=1"])
    ckpt = tmp_path / "runs/echo/gray_scott_reaction_diffusion/echo/best.pt"
    assert ckpt.exists()

    for task, frames in [("forecast", 16), ("backward", 8), ("interpolation", 8), ("generation", 8)]:
        out = tmp_path / f"eval_{task}.json"
        monkeypatch.setattr(sys, "argv", ["echo-evaluate", "--checkpoint", str(ckpt), "--data-root", str(well_root),
                                          "--task", task, "--num-frames", str(frames), "--members", "2",
                                          "--max-batches", "1", "--sampling-steps", "2", "--output", str(out)])
        evaluate.main()
        results = json.loads(out.read_text())
        assert results["num_windows"] > 0 and results["scale"] == "raw"
        if task == "generation":
            assert results["generated_frames"] == list(range(8)) and results["spectrum_log_error"] > 0
        else:
            assert results["rel_l2"] > 0 and results["fcrps"] > 0 and 0 <= results["rmsce"] <= 1
