"""Reproducible PyTorch training loops for the MAST autoencoder and dynamics forecaster."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@dataclass
class TrainConfig:
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 20
    patience: int = 5
    grad_clip: float = 1.0
    seed: int = 20260831
    optimizer: str = "adamw"
    loss: str = "mse"


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    name = cfg.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def _loss_fn(name: str) -> nn.Module:
    if name == "mse":
        return nn.MSELoss()
    if name == "huber":
        return nn.SmoothL1Loss(beta=1.0)
    raise ValueError(f"Unknown loss: {name}")


def _configure_float32(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: TrainConfig,
    output_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Train ``TrajectoryAutoencoder`` using normal-window reconstruction MSE."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    _configure_float32(device)
    model = model.to(device)
    optimizer = _build_optimizer(model, cfg)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_path = str(Path(output_dir) / "best.pt")
    last_path = str(Path(output_dir) / "last.pt")

    def _save(path: str, epoch: int, val_loss: Optional[float]) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val,
                "val_loss": val_loss,
                "history": history,
                "config": asdict(cfg),
            },
            path,
        )

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        total_loss, n_batches = 0.0, 0
        for x in train_loader:
            if isinstance(x, (list, tuple)):
                x = x[0]
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            x_hat, _ = model(x)
            loss = criterion(x_hat, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        val_loss: Optional[float] = None
        if val_loader is not None:
            model.eval()
            total_val, n_val = 0.0, 0
            with torch.no_grad():
                for x in val_loader:
                    if isinstance(x, (list, tuple)):
                        x = x[0]
                    x = x.to(device, non_blocking=True)
                    x_hat, _ = model(x)
                    total_val += float(criterion(x_hat, x).item()) * x.size(0)
                    n_val += x.size(0)
            val_loss = total_val / max(n_val, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss if val_loss is not None else float("nan"))

        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            _save(best_path, epoch, val_loss)
        _save(last_path, epoch, val_loss)

        print(
            f"[autoencoder] epoch {epoch:02d} | train {train_loss:.6f} | "
            f"val {val_loss if val_loss is not None else float('nan'):.6f} | {time.time() - t0:.1f}s"
        )
        if val_loss is not None and best_epoch >= 0 and (epoch - best_epoch) >= cfg.patience:
            break

    meta = {
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "best_val_loss": best_val,
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "epochs_run": len(history["train_loss"]),
    }
    with open(Path(output_dir) / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(Path(output_dir) / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def train_dynamics(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: TrainConfig,
    output_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Train ``DynamicsForecaster`` using multi-step normalized state forecasting loss."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    _configure_float32(device)
    model = model.to(device)
    optimizer = _build_optimizer(model, cfg)
    criterion = _loss_fn(cfg.loss)

    best_val = float("inf")
    best_epoch = -1
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_path = str(Path(output_dir) / "best.pt")
    last_path = str(Path(output_dir) / "last.pt")

    def _save(path: str, epoch: int, val_loss: Optional[float]) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val,
                "val_loss": val_loss,
                "history": history,
                "config": asdict(cfg),
            },
            path,
        )

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        total_loss, n_batches = 0.0, 0
        for history_b, control_b, target_b, *_ in train_loader:
            history_b = history_b.to(device, non_blocking=True)
            control_b = control_b.to(device, non_blocking=True)
            target_b = target_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model.predict_state(history_b, control_b)
            loss = criterion(pred, target_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        val_loss: Optional[float] = None
        if val_loader is not None:
            model.eval()
            total_val, n_val = 0.0, 0
            with torch.no_grad():
                for history_b, control_b, target_b, *_ in val_loader:
                    history_b = history_b.to(device, non_blocking=True)
                    control_b = control_b.to(device, non_blocking=True)
                    target_b = target_b.to(device, non_blocking=True)
                    pred = model.predict_state(history_b, control_b)
                    total_val += float(criterion(pred, target_b).item()) * history_b.size(0)
                    n_val += history_b.size(0)
            val_loss = total_val / max(n_val, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss if val_loss is not None else float("nan"))

        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            _save(best_path, epoch, val_loss)
        _save(last_path, epoch, val_loss)

        print(
            f"[dynamics] epoch {epoch:02d} | train {train_loss:.6f} | "
            f"val {val_loss if val_loss is not None else float('nan'):.6f} | {time.time() - t0:.1f}s"
        )
        if val_loss is not None and best_epoch >= 0 and (epoch - best_epoch) > cfg.patience:
            break

    meta = {
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "best_val_loss": best_val,
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "epochs_run": len(history["train_loss"]),
    }
    with open(Path(output_dir) / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(Path(output_dir) / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
