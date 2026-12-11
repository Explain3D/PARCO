"""Normal-manifold reference bank, abnormality evaluator, calibration, and trigger confirmation."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors


class ReferenceBank:
    """Normal-trajectory latent reference bank answering Euclidean k-NN distance queries."""

    def __init__(
        self,
        latents: np.ndarray,
        shot_ids: Sequence[str],
        window_starts: np.ndarray,
        k: int = 10,
    ):
        latents = np.asarray(latents, dtype=np.float32)
        if latents.ndim != 2:
            raise ValueError("latents must be 2D [N, D]")
        n = latents.shape[0]
        if len(shot_ids) != n or len(window_starts) != n:
            raise ValueError("shot_ids and window_starts must match latents length")

        self.latents = latents
        self.shot_ids: List[str] = [str(s) for s in shot_ids]
        self.window_starts = np.asarray(window_starts, dtype=np.int64)
        self.k = int(k)
        self._nn: Optional[NearestNeighbors] = None

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    @property
    def latent_dim(self) -> int:
        return int(self.latents.shape[1])

    def _fit(self) -> None:
        if self._nn is None:
            n_neighbors = min(self.k + 1, self.latents.shape[0])
            self._nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean").fit(self.latents)

    def knn_distance(self, queries: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        self._fit()
        n_needed = min(self.k + (1 if exclude_self else 0), self.latents.shape[0])
        dist, _ = self._nn.kneighbors(queries, n_neighbors=n_needed)
        if exclude_self:
            dist = dist[:, 1:]
        return dist.mean(axis=1)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        npz_path = path if path.endswith(".npz") else f"{path}.npz"
        np.savez_compressed(
            npz_path,
            latents=self.latents,
            window_starts=self.window_starts,
            k=np.array([self.k], dtype=np.int64),
        )
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_vectors": len(self),
                    "latent_dim": self.latent_dim,
                    "shot_ids": self.shot_ids,
                    "k": self.k,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "ReferenceBank":
        npz_path = path if path.endswith(".npz") else (f"{path}.npz" if os.path.exists(f"{path}.npz") else path)
        with np.load(npz_path, allow_pickle=False) as arrays:
            latents = arrays["latents"]
            window_starts = arrays["window_starts"]
            k = int(arrays["k"][0])
        with open(f"{path}.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(latents, meta["shot_ids"], window_starts, k=k)


class AbnormalityEvaluator:
    """Compute raw reconstruction MSE and raw latent k-NN distance on normalized windows ``[B, C, L]``."""

    def __init__(
        self,
        model: torch.nn.Module,
        normalizer,
        reference_bank: ReferenceBank,
        device: torch.device,
        batch_size: int = 512,
    ):
        self.model = model.to(device).eval()
        self.normalizer = normalizer
        self.reference_bank = reference_bank
        self.device = device
        self.batch_size = batch_size

    @torch.no_grad()
    def score_batch(self, windows_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        windows_norm = np.asarray(windows_norm, dtype=np.float32)
        if windows_norm.ndim == 2:
            windows_norm = windows_norm[None, :, :]
        recons, zs = [], []
        for b in range(0, len(windows_norm), self.batch_size):
            x = torch.from_numpy(windows_norm[b : b + self.batch_size]).to(self.device)
            x_hat, z = self.model(x)
            recons.append(((x_hat - x) ** 2).mean(dim=(1, 2)).cpu().numpy())
            zs.append(z.cpu().numpy())
        recon_raw = np.concatenate(recons, axis=0)
        z_all = np.concatenate(zs, axis=0)
        return recon_raw, self.reference_bank.knn_distance(z_all)


@dataclass
class CalibrationConfig:
    epsilon: float = 1e-6
    min_iqr: float = 1e-6
    weight_recon: float = 0.5
    weight_latent: float = 0.5
    crit_quantile: float = 0.90


class Calibration:
    """Validation-fitted median/IQR scaling and quantile threshold."""

    def __init__(
        self,
        median_recon: float,
        iqr_recon: float,
        median_latent: float,
        iqr_latent: float,
        weight_recon: float,
        weight_latent: float,
        a_crit: float,
        crit_quantile: float,
        epsilon: float = 1e-6,
    ):
        self.median_recon = float(median_recon)
        self.iqr_recon = float(iqr_recon)
        self.median_latent = float(median_latent)
        self.iqr_latent = float(iqr_latent)
        self.weight_recon = float(weight_recon)
        self.weight_latent = float(weight_latent)
        self.a_crit = float(a_crit)
        self.crit_quantile = float(crit_quantile)
        self.epsilon = float(epsilon)

    def scale_recon(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float64) - self.median_recon) / (self.iqr_recon + self.epsilon)

    def scale_latent(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float64) - self.median_latent) / (self.iqr_latent + self.epsilon)

    def combine(self, scaled_recon: np.ndarray, scaled_latent: np.ndarray) -> np.ndarray:
        return self.weight_recon * np.asarray(scaled_recon) + self.weight_latent * np.asarray(scaled_latent)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


def fit_calibration(
    a_recon_raw: np.ndarray,
    a_latent_raw: np.ndarray,
    cfg: Optional[CalibrationConfig] = None,
) -> Calibration:
    cfg = cfg or CalibrationConfig()
    r = np.asarray(a_recon_raw, dtype=np.float64)
    l = np.asarray(a_latent_raw, dtype=np.float64)
    med_r = float(np.median(r))
    iqr_r = max(float(np.percentile(r, 75) - np.percentile(r, 25)), cfg.min_iqr)
    med_l = float(np.median(l))
    iqr_l = max(float(np.percentile(l, 75) - np.percentile(l, 25)), cfg.min_iqr)

    cal = Calibration(
        med_r, iqr_r, med_l, iqr_l, cfg.weight_recon, cfg.weight_latent, 0.0, cfg.crit_quantile, cfg.epsilon
    )
    combined = cal.combine(cal.scale_recon(r), cal.scale_latent(l))
    cal.a_crit = float(np.quantile(combined, cfg.crit_quantile))
    return cal


def window_level_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Compute window-level AUROC and AUPRC."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return {"n": int(y_true.size), "auroc": float("nan"), "auprc": float("nan")}
    return {
        "n": int(y_true.size),
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
    }


def shot_balanced_auroc(
    y_shot: np.ndarray, score_shot: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> Tuple[float, float, float]:
    """Compute shot-level AUROC with 95% shot-resampling bootstrap confidence interval."""
    auroc = float(roc_auc_score(y_shot, score_shot))
    rng = np.random.default_rng(seed)
    n = len(y_shot)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = roc_auc_score(y_shot[idx], score_shot[idx]) if np.unique(y_shot[idx]).size >= 2 else np.nan
    return auroc, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def smooth_scores(scores: np.ndarray, smooth_ms: float, stride_ms: float) -> np.ndarray:
    """Trailing causal moving-average smoothing (no future leakage)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("smooth_scores expects a 1D array")
    k = int(round(smooth_ms / stride_ms))
    if k <= 1 or scores.size == 0:
        return scores.copy()
    k = min(k, scores.size)
    out = np.empty_like(scores)
    cum = np.cumsum(scores)
    out[: k - 1] = cum[: k - 1] / np.arange(1, k)
    out[k - 1 :] = (cum[k - 1 :] - np.r_[0.0, cum[: len(cum) - k]]) / k
    return out


def find_triggers(
    above: np.ndarray,
    window_start_ms: np.ndarray,
    min_duration_ms: float,
    stride_ms: float,
    max_gap_ms: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect persistent above-threshold runs using real elapsed timestamps."""
    above = np.asarray(above, dtype=bool)
    window_start_ms = np.asarray(window_start_ms, dtype=np.float64)
    if max_gap_ms is None:
        max_gap_ms = 1.5 * stride_ms

    trigger_times: List[float] = []
    run_lengths: List[int] = []
    run_start: Optional[int] = None
    run_last = -1

    def _close() -> None:
        nonlocal run_start
        if run_start is None:
            return
        if window_start_ms[run_last] - window_start_ms[run_start] >= min_duration_ms:
            trigger_times.append(float(window_start_ms[run_start]))
            run_lengths.append(run_last - run_start + 1)
        run_start = None

    for i in range(len(above) + 1):
        on = i < len(above) and above[i]
        if on:
            if run_start is None:
                run_start = i
                run_last = i
            else:
                if window_start_ms[i] - window_start_ms[run_last] > max_gap_ms:
                    _close()
                    run_start = i
                run_last = i
        else:
            _close()

    return np.asarray(trigger_times), np.asarray(run_lengths, dtype=np.int64)


def find_first_causal_confirmation(
    above: np.ndarray,
    timestamps_ms: np.ndarray,
    persistence_ms: float,
    stride_ms: float,
    max_gap_ms: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """Return the first window index at which elapsed above-threshold persistence is confirmed."""
    above = np.asarray(above, dtype=bool)
    timestamps_ms = np.asarray(timestamps_ms, dtype=np.float64)
    if max_gap_ms is None:
        max_gap_ms = 1.5 * stride_ms

    run_start: Optional[int] = None
    run_last = -1
    for i in range(len(above)):
        if above[i]:
            if run_start is None or (timestamps_ms[i] - timestamps_ms[run_last] > max_gap_ms):
                run_start = i
            run_last = i
            if timestamps_ms[i] - timestamps_ms[run_start] >= persistence_ms:
                return {
                    "run_start_index": int(run_start),
                    "run_start_time": float(timestamps_ms[run_start]),
                    "confirmation_index": int(i),
                    "confirmation_time": float(timestamps_ms[i]),
                    "run_length": int(i - run_start + 1),
                }
        else:
            run_start = None
            run_last = -1
    return None
