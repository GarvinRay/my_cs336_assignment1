import argparse
import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from cs336_basics.model_module import build_model
from cs336_basics.utils import AdamW, cross_entropy_loss
from cs336_basics.utils import lr_cosine_schedule
from cs336_basics.utils import gradient_clipping
def get_batch(
    dataset: np.ndarray,  # Can be memory-mapped! By using the load_dataset function below.
    batch_size: int,
    context_length: int,
    device: str = "cpu",
):
    max_start = len(dataset) - context_length
    start_indices = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([dataset[i : i + context_length] for i in start_indices])
    y = np.stack([dataset[i + 1 : i + context_length + 1] for i in start_indices])
    x = torch.from_numpy(x).long().to(device)
    y = torch.from_numpy(y).long().to(device)

    return (x, y)


def load_dataset(
    data_path: str,
    vocab_size: int,
    mmap_mode: str = "r",
    bin_dtype: str = "uint16",
) -> np.ndarray:
    """
    Load dataset using memory-mapped mode for memory efficiency.

    Args:
        data_path: Path to .npy file containing tokenized data
        vocab_size: Expected vocabulary size for validation
        mmap_mode: Mode for memory mapping (default: "r")
        bin_dtype: Data type of the binary file (default: "uint16")
    Returns:
        Memory-mapped numpy array
    """
    print(f"Loading dataset from {data_path}...")
    _DTYPE_MAP = {
        "uint16": np.uint16,
        "int32": np.int32,
        "uint32": np.uint32,
        "int64": np.int64,
        "uint64": np.uint64,
    }
    # Load with memory mapping for large datasets
    ext = os.path.splitext(data_path)[1].lower()

    if ext == ".npy":
        dataset = np.load(data_path, mmap_mode=mmap_mode)
    elif ext == ".bin":
        dt = _DTYPE_MAP.get(bin_dtype.lower())
        if dt is None:
            raise ValueError(f"Unsupported bin_dtype={bin_dtype}. Choose from {list(_DTYPE_MAP.keys())}")
        dataset = np.memmap(data_path, dtype=dt, mode="r")

    print(f"  Loaded {len(dataset):,} tokens")
    print(f"  Data type: {dataset.dtype}")
    print(f"  Memory-mapped: {isinstance(dataset, np.memmap)}")
    # Verify data integrity (ensure tokens are within [0, vocab_size-1])
    # TODO find the max and min in a large dataset is slow, consider faster ways if needed.
    # max_token = dataset.max()
    # min_token = dataset.min()
    # print(f"  Token range: [{min_token}, {max_token}]")
    # if max_token >= vocab_size:
    #     raise ValueError(
    #         f"Data contains token {max_token} >= vocab_size {vocab_size}. "
    #         f"Data may be corrupted or vocab_size is incorrect."
    #     )
    # if min_token < 0:
    #     raise ValueError(f"Data contains negative token {min_token}")
    # print(f"  ✓ Data integrity verified")
    return dataset


def save_checkpoints(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str,
    model_config: dict = None,
    optimizer_config: dict = None,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }
    if model_config is not None:
        checkpoint["model_config"] = model_config
    if optimizer_config is not None:
        checkpoint["optimizer_config"] = optimizer_config
    torch.save(checkpoint, out)


def load_checkpoint(
    ckpts: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Load training state from checkpoint file.

    Args:
        src: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into

    Returns:
        Iteration number from checkpoint
    """
    checkpoint = torch.load(ckpts, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint["iteration"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a language model.")
    parser.add_argument(
        "--config_path", dest="config_path", type=str, required=True, help="Path to training config YAML file"
    )
    return parser.parse_args()


def init_from_config(model_config: dict, optimizer_config: dict, device: torch.device):
    # ---- model ----
    model = build_model(**model_config)
    model.to(device)
    # ---- optimizer ----
    optimizer = AdamW(model.parameters(), **optimizer_config)
    return model, optimizer


def evaluate(
    model: nn.Module, dataset: np.ndarray, batch_size: int, context_length: int, device: torch.device, eval_batches: int
):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = get_batch(dataset, batch_size, context_length, device)
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            total_loss += loss.item()
    avg_loss = total_loss / eval_batches
    ppl = np.exp(avg_loss)
    model.train()  # remember to set back to train mode after evaluation
    return avg_loss, ppl


def setup_logger(log_dir: str, run_name: str, level: str = "INFO", to_file: bool = True) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(run_name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False  # 防止重复打印

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 清掉可能重复添加的 handler（比如你在 notebook/重复运行）
    if logger.handlers:
        logger.handlers.clear()

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if to_file:
        log_path = os.path.join(log_dir, f"{run_name}.log")
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger.info(f"Logging to_dir={log_dir}, run_name={run_name}, to_file={to_file}")
    return logger


def setup_wandb(wandb_cfg: dict, config: dict, run_name: str):
    if not wandb_cfg or not wandb_cfg.get("enabled", False):
        return None

    try:
        import wandb
    except Exception as e:
        # 不让 wandb 影响训练
        return None

    mode = wandb_cfg.get("mode", "online")
    if mode == "disabled":
        return None

    run = wandb.init(
        project=wandb_cfg.get("project", "cs336"),
        entity=wandb_cfg.get("entity", None),
        name=wandb_cfg.get("name", run_name),
        tags=wandb_cfg.get("tags", None),
        config=config,
        mode=mode,  # online/offline
    )
    return run


def log_metrics(logger, wandb_run, step: int, metrics: dict):
    # 控制台/文件
    msg = " | ".join([f"{k}={v:.4f}" if isinstance(v, (float, int)) else f"{k}={v}" for k, v in metrics.items()])
    logger.info(f"step={step} | {msg}")

    # wandb
    if wandb_run is not None:
        try:
            wandb_run.log(metrics, step=step)
        except Exception:
            pass


def main():
    # Model and optimizer configs (example values, should be set appropriately)
    args = parse_args()
    config_path = args.config_path
    import yaml

    with open(config_path, mode="r") as f:
        config = yaml.safe_load(f)
    model_config = config["model"]
    optimizer_config = config["optimizer"]
    scheduler_config = config.get("scheduler", {})
    train_config = config["training"]
    run_config = config.get("run", {})
    data_config = config["data"]
    resume_config = config.get("resume", {})

    device = torch.device(run_config.get("device", "cpu"))
    seed = run_config.get("seed", None)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    vocab_size = int(data_config["vocab_size"])
    data_format = data_config.get("format", {})
    mmap_mode = data_format.get("mmap_mode", "r")
    bin_dtype = data_format.get("bin_dtype", "uint16")
    train_path = data_config["train_path"]
    val_path = data_config["val_path"]

    train_dataset = load_dataset(train_path, vocab_size, mmap_mode=mmap_mode, bin_dtype=bin_dtype)
    val_dataset = load_dataset(val_path, vocab_size, mmap_mode=mmap_mode, bin_dtype=bin_dtype)

    batch_size = int(train_config["batch_size"])
    max_iters = int(train_config["max_iters"])
    grad_accum = int(train_config.get("gradient_accumulation_steps", 1))

    log_interval = int(train_config.get("log_interval", 10))
    eval_interval = int(train_config.get("eval_interval", 500))
    ckpt_interval = int(train_config.get("checkpoint_interval", 5000))
    eval_batches = int(train_config.get("eval_batches", 20))

    context_length = int(model_config["context_length"])
    ckpt_dir = train_config.get("checkpoint_dir", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    max_lr = float(optimizer_config["lr"])
    if "min_lr" in scheduler_config:
        min_lr = float(scheduler_config["min_lr"])
    else:
        min_lr_ratio = float(scheduler_config.get("min_lr_ratio", 0.1))
        min_lr = max_lr * min_lr_ratio
    warmup_iters = int(scheduler_config.get("warmup_steps", 0))
    cosine_cycle_iters = int(scheduler_config.get("total_steps", max_iters))

    optimizer_kwargs = {
        "lr": max_lr,
        "betas": tuple(optimizer_config.get("betas", (0.9, 0.999))),
        "eps": float(optimizer_config.get("eps", 1e-8)),
        "weight_decay": float(optimizer_config.get("weight_decay", 0.0)),
    }

    # Logging config
    logging_cfg = config.get("logging", {})
    run_name = logging_cfg.get("run_name", "run")
    logger = setup_logger(
        log_dir=logging_cfg.get("log_dir", "logs"),
        run_name=run_name,
        level=logging_cfg.get("level", "INFO"),
        to_file=logging_cfg.get("to_file", True),
    )
    wandb_run = setup_wandb(config.get("wandb", {}), config=config, run_name=run_name)

    # Initialize model and optimizer
    start_iteration = 0
    model, optimizer = init_from_config(model_config, optimizer_kwargs, device)
    resume_path = (resume_config or {}).get("path")
    if resume_path:
        logger.info(f"Resuming training from checkpoint {resume_path}...")
        start_iteration = load_checkpoint(resume_path, model, optimizer)
        logger.info(f"Resumed from iteration {start_iteration}")

    model.train()
    running_loss = 0.0
    t0 = time.time()

    for it in range(start_iteration, max_iters):
        lr = lr_cosine_schedule(
            it=it,
            max_learning_rate=max_lr,
            min_learning_rate=min_lr,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=cosine_cycle_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_dataset, batch_size, context_length, device)
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            loss = loss / grad_accum
            loss.backward()
            step_loss += loss.item()
        gradient_clipping(model.parameters(), max_l2_norm=train_config["max_grad_norm"])
        optimizer.step()
        running_loss += step_loss

        # ---- logging (train) ----
        if (it + 1) % log_interval == 0:
            dt = time.time() - t0
            avg_loss = running_loss / log_interval
            tokens = batch_size * context_length * log_interval * grad_accum
            toks_per_sec = tokens / max(dt, 1e-9)
            log_metrics(
                logger,
                wandb_run,
                it + 1,
                {
                    "train/loss": avg_loss,
                    "time/seconds_per_log_interval": dt,
                    "throughput/toks_per_sec": toks_per_sec,
                },
            )
            running_loss = 0.0
            t0 = time.time()

        # ---- evaluation ----
        if (it + 1) % eval_interval == 0:
            val_loss, val_ppl = evaluate(model, val_dataset, batch_size, context_length, device, eval_batches)
            log_metrics(
                logger,
                wandb_run,
                it + 1,
                {
                    "eval/loss": val_loss,
                    "eval/ppl": val_ppl,
                },
            )

        # ---- checkpoint ----
        if (it + 1) % ckpt_interval == 0:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_iter_{it + 1}.pt")
            save_checkpoints(model, optimizer, it + 1, ckpt_path, model_config, optimizer_kwargs)
            if logger is not None:
                logger.info(f"[ckpt] saved to {ckpt_path}")
            if wandb_run is not None:
                try:
                    wandb_run.log({"ckpt/path": ckpt_path}, step=it + 1)
                except Exception:
                    pass

    # final checkpoint
    final_path = os.path.join(ckpt_dir, "ckpt_final.pt")
    save_checkpoints(model, optimizer, max_iters, final_path, model_config, optimizer_kwargs)
    if logger is not None:
        logger.info(f"Done. Final checkpoint: {final_path}")
    if wandb_run is not None:
        try:
            wandb_run.log({"ckpt/final_path": final_path}, step=max_iters)
        except Exception:
            pass


if __name__ == "__main__":
    main()
