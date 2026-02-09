import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


def test_training_main_zero_iters_smoke(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    ckpt_dir = tmp_path / "checkpoints"
    log_dir = tmp_path / "logs"
    config_path = tmp_path / "train_smoke.yaml"

    np.arange(0, 512, dtype=np.uint16).tofile(train_bin)
    np.arange(0, 256, dtype=np.uint16).tofile(val_bin)

    config = {
        "run": {"device": "cpu", "seed": 0, "precision": "fp32"},
        "data": {
            "train_path": str(train_bin),
            "val_path": str(val_bin),
            "vocab_size": 50257,
            "format": {"kind": "bin", "mmap_mode": "r", "bin_dtype": "uint16"},
        },
        "model": {
            "vocab_size": 50257,
            "context_length": 16,
            "d_model": 32,
            "num_layers": 1,
            "num_heads": 4,
            "d_ff": 64,
            "rope_theta": 10000.0,
        },
        "optimizer": {
            "name": "adamw",
            "lr": 3e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.1,
        },
        "scheduler": {
            "name": "cosine_with_warmup",
            "warmup_steps": 1,
            "total_steps": 1,
            "min_lr": 3e-5,
        },
        "training": {
            "batch_size": 2,
            "max_iters": 0,
            "gradient_accumulation_steps": 1,
            "max_grad_norm": 1.0,
            "log_interval": 1,
            "eval_interval": 100,
            "eval_batches": 1,
            "checkpoint_interval": 100,
            "checkpoint_dir": str(ckpt_dir),
        },
        "resume": {"path": None},
        "logging": {"log_dir": str(log_dir), "run_name": "smoke", "level": "INFO", "to_file": False},
        "wandb": {"enabled": False},
    }

    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    cmd = [sys.executable, str(project_root / "cs336_basics" / "Training.py"), "--config_path", str(config_path)]
    result = subprocess.run(cmd, text=True, capture_output=True)

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert (ckpt_dir / "ckpt_final.pt").exists()
