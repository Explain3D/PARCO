"""Shot-disjoint independent confirmation evaluation for the frozen MAST dynamics and evaluator models.

Evaluates up to 400 validation shots strictly disjoint from training, early-stopping
checkpoint selection, and test benchmark cohorts. Reports aggregate shot-median
normalized MAE, control dependence, predicted-vs-observed abnormality consistency,
and three-way stratified silver-label statistics (silver_normal, silver_disruptive,
unlabeled; unlabeled shots are never treated as normal).
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

from parco_mast.channels import N_STATE_CHANNELS, STATE_IP_INDEX
from parco_mast.data import (
    FORECAST,
    HISTORY,
    RobustNormalizer,
    ShotCache,
    TokaMarkPaths,
    build_dynamics_windows,
    interpolate_short_gaps,
    load_task2_valid_shots,
)
from parco_mast.evaluator import ReferenceBank
from parco_mast.models import DynamicsForecaster, TrajectoryAutoencoder

N_EARLY_STOP_VAL = 300
CONFIRMATION_CAP = 400
MAX_ORIGINS = 10
N_BOOT = 2000
BOOT_SEED = 20260903


def _baselines(history: np.ndarray, future_len: int) -> Tuple[np.ndarray, np.ndarray]:
    x_t = history[:, -1:, :N_STATE_CHANNELS]
    slope = x_t - history[:, -2:-1, :N_STATE_CHANNELS]
    k = np.arange(future_len).reshape(1, -1, 1)
    return np.repeat(x_t, future_len, axis=1), x_t + (k + 1) * slope


def _paired_median_ci(
    a: Dict[int, float], b: Dict[int, float], n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    common = sorted(set(a) & set(b))
    if not common:
        return None, None, None
    diff = np.asarray([a[s] - b[s] for s in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(n_boot)])
    return float(np.median(diff)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _bootstrap_spearman_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        r, _ = stats.spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            vals.append(r)
    arr = np.asarray(vals)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tokamark-dir",
        default=os.environ.get("TOKAMARK_ROOT", ""),
        required="TOKAMARK_ROOT" not in os.environ,
    )
    ap.add_argument("--exp-dir", default="outputs/mast_parco")
    ap.add_argument("--train-seed", type=int, default=20260831)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = os.path.join(args.exp_dir, "confirmation")
    os.makedirs(out_dir, exist_ok=True)
    paths = TokaMarkPaths.from_root(args.tokamark_dir)
    device = torch.device(args.device)

    df = load_task2_valid_shots(paths)
    train_pool = df[df["train"]]["shot_id"].astype(int).tolist()
    val_pool = df[df["val"]]["shot_id"].astype(int).tolist()
    rng = np.random.default_rng(args.train_seed)
    if len(train_pool) > 1000:
        _ = rng.choice(train_pool, 1000, replace=False)
    early_stop = (
        set(rng.choice(val_pool, N_EARLY_STOP_VAL, replace=False).tolist())
        if len(val_pool) > N_EARLY_STOP_VAL
        else set(val_pool)
    )
    confirmation_shots = [s for s in val_pool if s not in early_stop][:CONFIRMATION_CAP]
    pd.DataFrame({"shot_id": confirmation_shots}).to_csv(
        os.path.join(out_dir, "mast_confirmation_shots.csv"), index=False
    )

    dyn = DynamicsForecaster()
    dyn.load_state_dict(
        torch.load(os.path.join(args.exp_dir, "dynamics", "best.pt"), map_location=device)["model_state_dict"]
    )
    dyn = dyn.to(device).eval()
    state_norm = RobustNormalizer.load(os.path.join(args.exp_dir, "dynamics", "state_normalizer"))
    act_norm = RobustNormalizer.load(os.path.join(args.exp_dir, "dynamics", "actuator_normalizer"))

    eval_model = TrajectoryAutoencoder()
    eval_model.load_state_dict(
        torch.load(os.path.join(args.exp_dir, "evaluator", "best.pt"), map_location=device)["model_state_dict"]
    )
    eval_model = eval_model.to(device).eval()
    eval_norm = RobustNormalizer.load(os.path.join(args.exp_dir, "evaluator", "normalizer"))
    bank = ReferenceBank.load(os.path.join(args.exp_dir, "evaluator", "reference_bank"))

    silver = pd.read_csv(os.path.join(args.exp_dir, "mast_silver_label_manifest.csv"))
    val_silver = silver[silver["original_split"] == "val"]
    normal_set = set(val_silver[val_silver["silver_label"] == "normal"]["shot_id"].astype(int))
    disrupt_set = set(val_silver[val_silver["silver_label"] == "disruptive"]["shot_id"].astype(int))
    assert not (normal_set & disrupt_set), "Silver normal/disruptive conflict detected"

    cache = ShotCache(paths.zarr_dir)
    hs, ha, fa, ts, sids = [], [], [], [], []
    for sid in confirmation_shots:
        state, act = cache.state_actuator(int(sid))
        state, act = interpolate_short_gaps(state), interpolate_short_gaps(act)
        w = build_dynamics_windows(state, act, HISTORY, FORECAST, 1, MAX_ORIGINS)
        if len(w["origins"]) == 0:
            continue
        hsn = state_norm.transform(w["history_state"])
        han = act_norm.transform(w["history_actuator"])
        fan = act_norm.transform(w["future_actuator"])
        tsn = state_norm.transform(w["target_state"])
        mask = (
            np.isfinite(hsn).all(axis=(1, 2))
            & np.isfinite(han).all(axis=(1, 2))
            & np.isfinite(fan).all(axis=(1, 2))
            & np.isfinite(tsn).all(axis=(1, 2))
        )
        if not mask.any():
            continue
        hs.append(hsn[mask])
        ha.append(han[mask])
        fa.append(fan[mask])
        ts.append(tsn[mask])
        sids.extend([int(sid)] * int(mask.sum()))

    hs_a = np.concatenate(hs).astype(np.float32)
    ha_a = np.concatenate(ha).astype(np.float32)
    fa_a = np.concatenate(fa).astype(np.float32)
    ts_a = np.concatenate(ts).astype(np.float32)
    sids_a = np.array(sids)
    hist_a = np.concatenate([hs_a, ha_a], axis=2)

    def _predict(h: np.ndarray, f: np.ndarray) -> np.ndarray:
        preds = []
        with torch.no_grad():
            for b in range(0, len(h), 512):
                preds.append(
                    dyn.predict_state(
                        torch.from_numpy(h[b : b + 512]).to(device),
                        torch.from_numpy(f[b : b + 512]).to(device),
                    )
                    .cpu()
                    .numpy()
                )
        return np.concatenate(preds, axis=0)

    pred_model = _predict(hist_a, fa_a)
    persist, linear = _baselines(hist_a, FORECAST)
    pred_held = _predict(hist_a, np.repeat(ha_a[:, -1:, :], FORECAST, axis=1))
    perm = np.random.default_rng(args.train_seed).permutation(len(fa_a))
    pred_shuf = _predict(hist_a, fa_a[perm])

    mae_model = np.abs(pred_model - ts_a).mean(axis=(1, 2))
    mae_persist = np.abs(persist - ts_a).mean(axis=(1, 2))
    mae_linear = np.abs(linear - ts_a).mean(axis=(1, 2))
    mae_held = np.abs(pred_held - ts_a).mean(axis=(1, 2))
    mae_shuf = np.abs(pred_shuf - ts_a).mean(axis=(1, 2))

    shot_ids_u = sorted(int(s) for s in np.unique(sids_a))

    def _shot_med_dict(arr: np.ndarray) -> Dict[int, float]:
        return {s: float(np.median(arr[sids_a == s])) for s in shot_ids_u}

    sm = {
        "model": _shot_med_dict(mae_model),
        "persistence": _shot_med_dict(mae_persist),
        "linear": _shot_med_dict(mae_linear),
    }
    cm = {
        "factual": sm["model"],
        "held": _shot_med_dict(mae_held),
        "shuffled": _shot_med_dict(mae_shuf),
    }

    pred_phys = state_norm.inverse_transform(pred_model)
    ts_phys = state_norm.inverse_transform(ts_a)
    phys_per_ch = np.abs(pred_phys - ts_phys).mean(axis=(0, 1))

    def _latent_scores(traj_phys: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for b in range(0, len(traj_phys), 512):
                x = eval_norm.transform(traj_phys[b : b + 512]).transpose(0, 2, 1).astype(np.float32)
                z = eval_model.encoder(torch.from_numpy(x).to(device)).cpu().numpy()
                out.append(bank.knn_distance(z))
        return np.concatenate(out)

    a_pred = _shot_med_dict(_latent_scores(pred_phys))
    a_obs = _shot_med_dict(_latent_scores(ts_phys))
    so_arr = np.array([a_obs[s] for s in shot_ids_u])
    sp_arr = np.array([a_pred[s] for s in shot_ids_u])
    rho, _ = stats.spearmanr(so_arr, sp_arr)
    rho_lo, rho_hi = _bootstrap_spearman_ci(so_arr, sp_arr)

    def _label_of(sid: int) -> str:
        if sid in normal_set:
            return "silver_normal"
        if sid in disrupt_set:
            return "silver_disruptive"
        return "unlabeled"

    rows = [
        {
            "shot_id": s,
            "silver_group": _label_of(s),
            "model": sm["model"][s],
            "persistence": sm["persistence"][s],
            "linear": sm["linear"][s],
            "factual": cm["factual"][s],
            "held": cm["held"][s],
            "shuffled": cm["shuffled"][s],
        }
        for s in shot_ids_u
    ]
    eval_df = pd.DataFrame(rows)
    eval_df[["shot_id", "model", "persistence", "linear"]].to_csv(
        os.path.join(out_dir, "mast_forecast_results.csv"), index=False
    )
    eval_df[["shot_id", "factual", "held", "shuffled"]].to_csv(
        os.path.join(out_dir, "mast_control_dependence_results.csv"), index=False
    )
    eval_df.to_csv(os.path.join(out_dir, "mast_evaluated_shots_with_labels.csv"), index=False)

    groups = {}
    for gname in ("silver_normal", "silver_disruptive", "unlabeled"):
        sub = eval_df[eval_df["silver_group"] == gname]
        n = int(len(sub))
        status = "available" if n >= 20 else ("underpowered" if n >= 10 else "unavailable_for_inference")
        gdict: Dict = {"n_shots": n, "inference_status": status}
        for col in ("model", "persistence", "linear", "factual", "held", "shuffled"):
            gdict[f"{col}_median"] = float(np.median(sub[col])) if n else None
        for a_col, b_col, tag in (
            ("model", "persistence", "model_minus_persistence"),
            ("model", "linear", "model_minus_linear"),
            ("factual", "held", "factual_minus_held"),
            ("factual", "shuffled", "factual_minus_shuffled"),
        ):
            med, lo, hi = _paired_median_ci(
                dict(zip(sub["shot_id"], sub[a_col])), dict(zip(sub["shot_id"], sub[b_col]))
            )
            gdict[tag] = {"median_diff": med, "ci95": [lo, hi] if n >= 10 else None, "status": status}
        groups[gname] = gdict

    result = {
        "device": "MAST",
        "n_confirmation_shots_requested": len(confirmation_shots),
        "n_shots_evaluated": len(shot_ids_u),
        "n_windows": int(len(hs_a)),
        "shot_median_normalized_mae": {
            m: float(np.median(list(sm[m].values()))) for m in ("model", "persistence", "linear")
        },
        "paired_differences": {
            f"model_minus_{b}": {
                "median_diff": _paired_median_ci(sm["model"], sm[b])[0],
                "ci95": list(_paired_median_ci(sm["model"], sm[b])[1:]),
            }
            for b in ("persistence", "linear")
        },
        "control_dependence_shot_median_mae": {
            c: float(np.median(list(cm[c].values()))) for c in ("factual", "held", "shuffled")
        },
        "control_paired": {
            f"factual_minus_{b}": {
                "median_diff": _paired_median_ci(cm["factual"], cm[b])[0],
                "ci95": list(_paired_median_ci(cm["factual"], cm[b])[1:]),
            }
            for b in ("held", "shuffled")
        },
        "physical_mae": {
            "median_channel_mae": float(np.median(phys_per_ch)),
            "ip_mae": float(phys_per_ch[STATE_IP_INDEX]),
        },
        "abnormality_consistency": {
            "n_shots": len(shot_ids_u),
            "shot_level_spearman": float(rho),
            "shot_level_spearman_ci95": [rho_lo, rho_hi],
        },
        "silver_label_groups": groups,
    }
    with open(os.path.join(out_dir, "mast_confirmation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
