"""MAST TokaMark Zarr reader, 200 Hz window builders, and median/IQR normalizer.

Window convention at origin index ``i``:
    history_state    = state[i - H : i]
    history_actuator = actuator[i - H : i]
    future_actuator  = actuator[i : i + F]
    target_state     = state[i : i + F]
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .channels import (
    ACTUATOR_SIGNALS,
    FAST_SOURCES,
    N_ACTUATOR_CHANNELS,
    N_STATE_CHANNELS,
    REQUIRED_SIGNAL_KEYS,
    STATE_SIGNALS,
)

DATA_VERSION = "mast-task2-1-200hz-v1"

SAMPLE_RATE_HZ = 200
DT_MS = 5.0
HISTORY = 20        # 100 ms @ 200 Hz
FORECAST = 10       # 50 ms @ 200 Hz
STRIDE = 1          # 5 ms @ 200 Hz
MAX_INTERP_GAP = 5  # <= 25 ms internal NaN runs linearly interpolated


@dataclass
class TokaMarkPaths:
    """Resolved file paths inside a TokaMark v1 root directory."""

    zarr_dir: str
    splits_csv: str
    availability_csv: str
    shot_summary_csv: str
    shots_stats_csv: str

    @classmethod
    def from_root(cls, root: str) -> "TokaMarkPaths":
        return cls(
            zarr_dir=os.path.join(root, "v1"),
            splits_csv=os.path.join(root, "src", "tokamark", "metadata", "TokaMark_data_splits.csv"),
            availability_csv=os.path.join(root, "src", "MAST_tools", "metadata", "signal_availability.csv"),
            shot_summary_csv=os.path.join(root, "artifacts", "preprocessing_stats", "shot_summary.csv"),
            shots_stats_csv=os.path.join(root, "artifacts", "shots_stats", "shots_stats_all.csv"),
        )


def load_task2_valid_shots(paths: TokaMarkPaths) -> pd.DataFrame:
    """Return shots with full task 2-1 signal coverage and non-negative plasma current."""
    splits = pd.read_csv(paths.splits_csv)
    avail = pd.read_csv(paths.availability_csv, dtype={"shot_id": str})
    summary = pd.read_csv(paths.shot_summary_csv, usecols=["shot_id", "ip_negative"])

    cols = [c for c in REQUIRED_SIGNAL_KEYS if c in avail.columns]
    avail["_full"] = avail[cols].all(axis=1)
    full = avail[["shot_id", "_full"]].copy()
    full["shot_id"] = full["shot_id"].astype(int)

    df = (
        splits[["shot_id", "train", "val", "test"]]
        .merge(full, on="shot_id", how="inner")
        .merge(summary, on="shot_id", how="inner")
    )
    return df[df["_full"] & (~df["ip_negative"])].copy()


def read_shot(shot_id: int, zarr_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one MAST shot from Zarr and align state/actuator to the 200 Hz grid.

    Returns ``(state [N, 29], actuator [N, 5], time [N])``. Missing or truncated
    channels are padded with ``NaN`` (never zero-filled).
    """
    import zarr

    path = os.path.join(zarr_dir, f"{shot_id}.zarr")
    g = zarr.open_group(path, mode="r")

    if "equilibrium" in g and "time" in g["equilibrium"].array_keys():
        eq_time = np.asarray(g["equilibrium"]["time"][:], dtype=np.float64)
    else:
        eq_time = np.asarray(g["summary"]["time"][:], dtype=np.float64)[::20]

    sum_time_dec = np.asarray(g["summary"]["time"][:], dtype=np.float64)[::20]
    n_common = int(min(len(eq_time), len(sum_time_dec)))
    time = eq_time[:n_common].copy()

    def _read_signal(source: str, signal: str, n_ch: int) -> np.ndarray:
        if source not in g:
            return np.full((n_ch, n_common), np.nan, dtype=np.float64)
        grp = g[source]
        if signal not in grp.array_keys():
            return np.full((n_ch, n_common), np.nan, dtype=np.float64)
        v = np.asarray(grp[signal][:], dtype=np.float64)
        if source in FAST_SOURCES:
            v = v[..., ::20]
        if v.ndim == 1:
            v = v[None, :]
        if v.shape[1] >= n_common:
            return v[:, :n_common]
        pad = np.full((v.shape[0], n_common - v.shape[1]), np.nan, dtype=np.float64)
        return np.concatenate([v, pad], axis=1)

    state = np.concatenate([_read_signal(s, sig, c) for s, sig, c in STATE_SIGNALS], axis=0).T
    actuator = np.concatenate([_read_signal(s, sig, c) for s, sig, c in ACTUATOR_SIGNALS], axis=0).T
    return state.astype(np.float64), actuator.astype(np.float64), time


class ShotCache:
    """In-memory cache of resampled 200 Hz MAST shot arrays."""

    def __init__(self, zarr_dir: str):
        self.zarr_dir = zarr_dir
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get(self, shot_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if shot_id not in self._cache:
            self._cache[shot_id] = read_shot(shot_id, self.zarr_dir)
        return self._cache[shot_id]

    def state_actuator(self, shot_id: int) -> Tuple[np.ndarray, np.ndarray]:
        state, actuator, _ = self.get(shot_id)
        return state, actuator


def interpolate_short_gaps(x: np.ndarray, max_gap: int = MAX_INTERP_GAP) -> np.ndarray:
    """Linearly interpolate internal NaN runs of length ``<= max_gap`` per channel."""
    if not np.isnan(x).any():
        return x
    out = x.copy()
    n, c = out.shape
    idx = np.arange(n, dtype=float)
    for j in range(c):
        col = out[:, j]
        nan_mask = np.isnan(col)
        if not nan_mask.any():
            continue
        starts = np.flatnonzero(nan_mask & ~np.concatenate(([False], nan_mask[:-1])))
        for start in starts:
            run = 0
            while start + run < n and nan_mask[start + run]:
                run += 1
            if run <= max_gap and start > 0 and start + run < n:
                left, right = start - 1, start + run
                col[start : start + run] = np.interp(
                    idx[start : start + run],
                    np.array([left, right], dtype=float),
                    np.array([col[left], col[right]], dtype=float),
                )
        out[:, j] = col
    return out


def build_dynamics_windows(
    state: np.ndarray,
    actuator: np.ndarray,
    history: int = HISTORY,
    forecast: int = FORECAST,
    stride: int = STRIDE,
    max_origins: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Slice causal history/forecast windows from a single resampled shot."""
    n = state.shape[0]
    lo, hi = history, n - forecast + 1
    if hi <= lo:
        return {
            "origins": np.array([], dtype=np.int64),
            "history_state": np.empty((0, history, N_STATE_CHANNELS), dtype=np.float32),
            "history_actuator": np.empty((0, history, N_ACTUATOR_CHANNELS), dtype=np.float32),
            "future_actuator": np.empty((0, forecast, N_ACTUATOR_CHANNELS), dtype=np.float32),
            "target_state": np.empty((0, forecast, N_STATE_CHANNELS), dtype=np.float32),
        }

    origins = np.arange(lo, hi, stride, dtype=np.int64)
    if max_origins is not None and len(origins) > max_origins:
        origins = origins[np.linspace(0, len(origins) - 1, max_origins).astype(np.int64)]

    m = len(origins)
    hs = np.empty((m, history, N_STATE_CHANNELS), dtype=np.float32)
    ha = np.empty((m, history, N_ACTUATOR_CHANNELS), dtype=np.float32)
    fa = np.empty((m, forecast, N_ACTUATOR_CHANNELS), dtype=np.float32)
    ts = np.empty((m, forecast, N_STATE_CHANNELS), dtype=np.float32)
    for k, i in enumerate(origins):
        hs[k] = state[i - history : i]
        ha[k] = actuator[i - history : i]
        fa[k] = actuator[i : i + forecast]
        ts[k] = state[i : i + forecast]
    return {
        "origins": origins,
        "history_state": hs,
        "history_actuator": ha,
        "future_actuator": fa,
        "target_state": ts,
    }


def build_evaluator_windows(
    state: np.ndarray,
    window_len: int = FORECAST,
    max_per_shot: int = 50,
    exclude_last: int = 10,
    stride: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract fixed-length state windows ``[M, window_len, C]`` and start indices."""
    n = state.shape[0]
    hi = n - window_len - exclude_last + 1
    if hi <= 0:
        return (
            np.empty((0, window_len, state.shape[1]), dtype=np.float32),
            np.array([], dtype=np.int64),
        )
    if stride is None:
        stride = max(1, hi // max_per_shot) if hi > max_per_shot else 1
    starts = np.arange(0, hi, stride, dtype=np.int64)
    if len(starts) > max_per_shot:
        starts = starts[np.linspace(0, len(starts) - 1, max_per_shot).astype(np.int64)]
    wins = np.empty((len(starts), window_len, state.shape[1]), dtype=np.float32)
    for k, s in enumerate(starts):
        wins[k] = state[s : s + window_len]
    return wins, starts


class RobustNormalizer:
    """Per-channel ``(x - median) / (iqr + epsilon)`` normalizer."""

    def __init__(
        self,
        median: np.ndarray,
        iqr: np.ndarray,
        epsilon: float = 1e-6,
        channel_names: Optional[List[str]] = None,
    ):
        self.median = np.asarray(median, dtype=np.float64)
        self.iqr = np.asarray(iqr, dtype=np.float64)
        if self.iqr.shape != self.median.shape:
            raise ValueError("median and iqr must have matching shapes")
        self.epsilon = float(epsilon)
        self.n_channels = int(self.median.shape[0])
        self.channel_names = (
            list(channel_names)
            if channel_names is not None
            else [f"ch_{i}" for i in range(self.n_channels)]
        )

    @classmethod
    def fit_from_arrays(
        cls,
        arrays: Sequence[np.ndarray],
        channel_names: Optional[List[str]] = None,
        epsilon: float = 1e-6,
        min_iqr: float = 1e-6,
    ) -> "RobustNormalizer":
        finite_rows = []
        for arr in arrays:
            mask = np.isfinite(arr).all(axis=-1)
            if mask.any():
                finite_rows.append(arr[mask].astype(np.float64))
        if not finite_rows:
            raise ValueError("RobustNormalizer received no finite rows")
        all_rows = np.concatenate(finite_rows, axis=0)
        median = np.median(all_rows, axis=0)
        iqr = np.percentile(all_rows, 75, axis=0) - np.percentile(all_rows, 25, axis=0)
        iqr = np.maximum(iqr, min_iqr)
        return cls(median, iqr, epsilon=epsilon, channel_names=channel_names)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {x.shape[-1]}")
        return (x - self.median) / (self.iqr + self.epsilon)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {x.shape[-1]}")
        return x * (self.iqr + self.epsilon) + self.median

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        npz_path = path if path.endswith(".npz") else f"{path}.npz"
        json_path = f"{path}.json"
        np.savez_compressed(
            npz_path,
            median=self.median.astype(np.float32),
            iqr=self.iqr.astype(np.float32),
            epsilon=np.array([self.epsilon], dtype=np.float32),
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "data_version": DATA_VERSION,
                    "channel_order": self.channel_names,
                    "n_channels": self.n_channels,
                    "epsilon": self.epsilon,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "RobustNormalizer":
        npz_path = path if path.endswith(".npz") else (f"{path}.npz" if os.path.exists(f"{path}.npz") else path)
        with np.load(npz_path, allow_pickle=False) as data:
            median = data["median"].astype(np.float64)
            iqr = data["iqr"].astype(np.float64)
            eps = float(data["epsilon"][0])
        channel_names = None
        json_path = f"{path}.json"
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                channel_names = json.load(f).get("channel_order")
        return cls(median, iqr, epsilon=eps, channel_names=channel_names)
