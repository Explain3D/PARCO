"""Empirical coil-voltage support constraints and Dykstra + forward-slew feasibility repair."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .channels import N_COIL_CHANNELS
from .data import ShotCache, interpolate_short_gaps


def build_empirical_coil_constraints(
    train_shots: Sequence[int], cache: ShotCache, max_interp_gap: int = 5
) -> Dict:
    """Estimate per-channel coil-voltage magnitude bounds, IQR, and slew from training shots."""
    vals, slews = [], []
    for sid in train_shots:
        _, act = cache.state_actuator(int(sid))
        cv = interpolate_short_gaps(act[:, :N_COIL_CHANNELS], max_interp_gap)
        cv = cv[np.isfinite(cv).all(axis=1)]
        if cv.shape[0] < 2:
            continue
        vals.append(cv.astype(np.float32))
        slews.append(np.abs(np.diff(cv, axis=0)).astype(np.float32))

    v = np.concatenate(vals, axis=0) if vals else np.zeros((0, N_COIL_CHANNELS), np.float32)
    s = np.concatenate(slews, axis=0) if slews else np.zeros((0, N_COIL_CHANNELS), np.float32)

    q0_5 = np.percentile(v, 0.5, axis=0)
    q99_5 = np.percentile(v, 99.5, axis=0)
    median = np.median(v, axis=0)
    iqr = np.maximum(np.percentile(v, 75, axis=0) - np.percentile(v, 25, axis=0), 1e-6)
    slew = np.percentile(s, 99.5, axis=0)

    q0_5 = np.minimum(q0_5, median)
    q99_5 = np.maximum(q99_5, median)
    return {
        "bounds_low": q0_5.astype(np.float64),
        "bounds_high": q99_5.astype(np.float64),
        "median": median.astype(np.float64),
        "iqr": iqr.astype(np.float64),
        "slew": slew.astype(np.float64),
        "n_shots_loaded": int(len(train_shots)),
        "n_value_rows": int(v.shape[0]),
    }


def effective_constraints(
    bounds_low: np.ndarray,
    bounds_high: np.ndarray,
    slew: np.ndarray,
    factual_cv: np.ndarray,
    last_known: np.ndarray,
) -> Dict:
    """Minimally expand global empirical bounds and slew to contain the factual trajectory."""
    bounds_low = np.asarray(bounds_low, dtype=np.float64)
    bounds_high = np.asarray(bounds_high, dtype=np.float64)
    slew = np.asarray(slew, dtype=np.float64)
    factual_cv = np.asarray(factual_cv, dtype=np.float64)
    last_known = np.asarray(last_known, dtype=np.float64)

    low = np.minimum(bounds_low, factual_cv.min(axis=0))
    high = np.maximum(bounds_high, factual_cv.max(axis=0))
    seq = np.vstack([last_known[None, :], factual_cv])
    factual_max_slew = np.abs(np.diff(seq, axis=0)).max(axis=0)
    eff_slew = np.maximum(slew, factual_max_slew)

    return {
        "low": low,
        "high": high,
        "slew": eff_slew,
        "bounds_expanded": (low < bounds_low) | (high > bounds_high),
        "slew_expanded": eff_slew > slew,
        "factual_max_slew": factual_max_slew,
    }


def _slew_forward(u: np.ndarray, slew: np.ndarray, last_known: np.ndarray) -> np.ndarray:
    u = u.copy()
    u[0] = np.clip(u[0], last_known - slew, last_known + slew)
    for t in range(1, u.shape[0]):
        u[t] = np.clip(u[t], u[t - 1] - slew, u[t - 1] + slew)
    return u


def _slew_forward_batch(u: np.ndarray, slew: np.ndarray, last_known: np.ndarray) -> np.ndarray:
    u = u.copy()
    u[:, 0] = np.clip(u[:, 0], last_known - slew, last_known + slew)
    for t in range(1, u.shape[1]):
        u[:, t] = np.clip(u[:, t], u[:, t - 1] - slew, u[:, t - 1] + slew)
    return u


def _feasible(
    u: np.ndarray, low: np.ndarray, high: np.ndarray, slew: np.ndarray, last_known: np.ndarray, tol: float
) -> bool:
    if not np.isfinite(u).all():
        return False
    if (u < low - tol).any() or (u > high + tol).any():
        return False
    seq = np.vstack([last_known[None, :], u])
    return not (np.abs(np.diff(seq, axis=0)) > slew + tol).any()


def _slew_violation_mask_batch(
    u: np.ndarray, slew: np.ndarray, last_known: np.ndarray, tol: float
) -> np.ndarray:
    seq = np.concatenate([np.broadcast_to(last_known, (u.shape[0], 1, u.shape[2])), u], axis=1)
    return (np.abs(np.diff(seq, axis=1)) > slew + tol).any(axis=(1, 2))


def _dykstra_box_slew(
    u: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    slew: np.ndarray,
    last_known: np.ndarray,
    n_iter: int,
    tol: float,
) -> Tuple[np.ndarray, bool]:
    p = np.zeros_like(u)
    q = np.zeros_like(u)
    for _ in range(n_iter):
        u_prev = u.copy()
        y = np.clip(u + p, low, high)
        p = u + p - y
        u = y
        y = _slew_forward(u + q, slew, last_known)
        q = u + q - y
        u = y
        if _feasible(u, low, high, slew, last_known, tol) and np.abs(u - u_prev).max() < tol:
            return u, True
    return u, False


def _dykstra_box_slew_batch(
    u: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    slew: np.ndarray,
    last_known: np.ndarray,
    n_iter: int,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    b = u.shape[0]
    p = np.zeros_like(u)
    q = np.zeros_like(u)
    converged = np.zeros(b, dtype=bool)
    final_u = np.empty_like(u)
    for _ in range(n_iter):
        u_prev = u.copy()
        y = np.clip(u + p, low, high)
        p = u + p - y
        u = y
        y = _slew_forward_batch(u + q, slew, last_known)
        q = u + q - y
        u = y
        box_viol = ((u < low - tol) | (u > high + tol)).any(axis=(1, 2))
        slew_viol = _slew_violation_mask_batch(u, slew, last_known, tol)
        finite = np.isfinite(u).all(axis=(1, 2))
        changed = np.abs(u - u_prev).max(axis=(1, 2)) >= tol
        conv = (~box_viol) & (~slew_viol) & finite & (~changed)
        newly = conv & ~converged
        if newly.any():
            final_u[newly] = u[newly]
            converged |= newly
        if converged.all():
            break
    return np.where(converged[:, None, None], final_u, u), converged


def count_violations(
    u: np.ndarray,
    *,
    bounds_low: np.ndarray,
    bounds_high: np.ndarray,
    iqr: np.ndarray,
    slew: np.ndarray,
    factual: np.ndarray,
    last_known: np.ndarray,
    trust_radius: float = 0.5,
    tol: float = 1e-3,
) -> Dict[str, int]:
    """Count magnitude, trust-region, slew, and non-finite violations on a trajectory ``[F, C]``."""
    u = np.asarray(u, dtype=np.float64)
    bounds_viol = int((u < bounds_low - tol).sum() + (u > bounds_high + tol).sum())
    trust = np.abs((u - factual) / np.maximum(iqr, 1e-9))
    trust_viol = int((trust > trust_radius + tol).sum())
    slew_seq = np.abs(np.diff(np.vstack([last_known[None, :], u]), axis=0))
    slew_viol = int((slew_seq > slew + tol).sum())
    return {
        "bounds_violations": bounds_viol,
        "trust_violations": trust_viol,
        "slew_violations": slew_viol,
        "nonfinite": int(not np.isfinite(u).all()),
    }


def project_feasible(
    u: np.ndarray,
    *,
    bounds_low: np.ndarray,
    bounds_high: np.ndarray,
    iqr: np.ndarray,
    slew: np.ndarray,
    factual: np.ndarray,
    last_known: np.ndarray,
    trust_radius: float = 0.5,
    n_iter: int = 100,
    tol: float = 1e-4,
    safety_margin: float = 1e-2,
) -> Optional[np.ndarray]:
    """Repair ``u [F, C]`` onto bounds ∩ trust-region ∩ slew; return ``float32`` or ``None``."""
    u = np.asarray(u, dtype=np.float64).copy()
    low = np.maximum(bounds_low, factual - trust_radius * iqr) + safety_margin
    high = np.minimum(bounds_high, factual + trust_radius * iqr) - safety_margin
    slew_t = np.maximum(slew - safety_margin, 0.0)
    u, _ = _dykstra_box_slew(u, low, high, slew_t, last_known, n_iter, tol)
    u32 = u.astype(np.float32)
    v = count_violations(
        u32,
        bounds_low=bounds_low,
        bounds_high=bounds_high,
        iqr=iqr,
        slew=slew,
        factual=factual,
        last_known=last_known,
        trust_radius=trust_radius,
        tol=1e-3,
    )
    if v["bounds_violations"] or v["trust_violations"] or v["slew_violations"] or v["nonfinite"]:
        return None
    return u32


def project_feasible_batch(
    u: np.ndarray,
    *,
    bounds_low: np.ndarray,
    bounds_high: np.ndarray,
    iqr: np.ndarray,
    slew: np.ndarray,
    factual: np.ndarray,
    last_known: np.ndarray,
    trust_radius: float = 0.5,
    n_iter: int = 100,
    tol: float = 1e-4,
    safety_margin: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Repair a batch ``u [B, F, C]``; return ``(u32, feasible_mask)``."""
    u = np.asarray(u, dtype=np.float64).copy()
    low = np.maximum(bounds_low, factual - trust_radius * iqr) + safety_margin
    high = np.minimum(bounds_high, factual + trust_radius * iqr) - safety_margin
    slew_t = np.maximum(slew - safety_margin, 0.0)
    u, _ = _dykstra_box_slew_batch(u, low, high, slew_t, last_known, n_iter, tol)
    u32 = u.astype(np.float32)

    u64 = u32.astype(np.float64)
    bounds_viol = ((u64 < bounds_low - 1e-3) | (u64 > bounds_high + 1e-3)).any(axis=(1, 2))
    trust = np.abs((u64 - factual) / np.maximum(iqr, 1e-9))
    trust_viol = (trust > trust_radius + 1e-3).any(axis=(1, 2))
    slew_viol = _slew_violation_mask_batch(u64, slew, last_known, tol=1e-3)
    nonfinite = ~np.isfinite(u64).all(axis=(1, 2))
    return u32, ~(bounds_viol | trust_viol | slew_viol | nonfinite)
