"""Train the MAST causal dynamics forecaster and evaluate validation forecasting and control dependence."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset

from parco_mast.channels import (
    ACTUATOR_CHANNEL_NAMES,
    N_STATE_CHANNELS,
    STATE_CHANNEL_NAMES,
    STATE_IP_INDEX,
)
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
from parco_mast.training import TrainConfig, set_seed, train_dynamics

N_TRAIN_SHOTS = 1000
N_VAL_SHOTS = 300
MAX_ORIGINS_TRAIN = 50
MAX_ORIGINS_VAL = 10


def _build_windows(
    shot_ids: Sequence[int],
    cache: ShotCache,
    state_norm: RobustNormalizer,
    act_norm: RobustNormalizer,
    max_origins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hs, ha, fa, ts, sids = [], [], [], [], []
    for sid in shot_ids:
        state, act = cache.state_actuator(int(sid))
        state = interpolate_short_gaps(state)
        act = interpolate_short_gaps(act)
        w = build_dynamics_windows(state, act, HISTORY, FORECAST, 1, max_origins)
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
        hs.append(hsn[mask])
        ha.append(han[mask])
        fa.append(fan[mask])
        ts.append(tsn[mask])
        sids.extend([int(sid)] * int(mask.sum()))
    return (
        np.concatenate(hs).astype(np.float32),
        np.concatenate(ha).astype(np.float32),
        np.concatenate(fa).astype(np.float32),
        np.concatenate(ts).astype(np.float32),
        np.array(sids),
    )


def _baselines(history: np.ndarray, future_len: int) -> Tuple[np.ndarray, np.ndarray]:
    x_t = history[:, -1:, :N_STATE_CHANNELS]
    slope = x_t - history[:, -2:-1, :N_STATE_CHANNELS]
    k = np.arange(future_len).reshape(1, -1, 1)
    return np.repeat(x_t, future_len, axis=1), x_t + (k + 1) * slope


def _paired_mean_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(n_boot)])
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _predict_batched(model: DynamicsForecaster, hist: np.ndarray, fa: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for b in range(0, len(hist), 512):
            hb = torch.from_numpy(hist[b : b + 512]).to(device)
            fb = torch.from_numpy(fa[b : b + 512]).to(device)
            preds.append(model.predict_state(hb, fb).cpu().numpy())
    return np.concatenate(preds, axis=0)


def _actuator_gradient_norms(
    dyn: DynamicsForecaster,
    eval_model: TrajectoryAutoencoder,
    state_norm: RobustNormalizer,
    eval_norm: RobustNormalizer,
    bank_np: np.ndarray,
    hist: np.ndarray,
    fa: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    dyn.eval()
    eval_model.eval()
    hist_t = torch.from_numpy(hist).to(device)
    fa_t = torch.from_numpy(fa).to(device).requires_grad_(True)

    pred_norm = dyn.predict_state(hist_t, fa_t)
    med_s = torch.tensor(state_norm.median, dtype=torch.float32, device=device).reshape(1, 1, -1)
    iqr_s = torch.tensor(state_norm.iqr, dtype=torch.float32, device=device).reshape(1, 1, -1)
    pred_phys = pred_norm * (iqr_s + state_norm.epsilon) + med_s

    med_e = torch.tensor(eval_norm.median, dtype=torch.float32, device=device).reshape(1, 1, -1)
    iqr_e = torch.tensor(eval_norm.iqr, dtype=torch.float32, device=device).reshape(1, 1, -1)
    pred_eval = ((pred_phys - med_e) / (iqr_e + eval_norm.epsilon)).permute(0, 2, 1)
    z = eval_model.encoder(pred_eval)

    n_nb = min(10, len(bank_np))
    nn = NearestNeighbors(n_neighbors=n_nb, metric="euclidean").fit(bank_np)
    _, idx = nn.kneighbors(z.detach().cpu().numpy(), n_neighbors=n_nb)
    neighbors = torch.from_numpy(bank_np[idx]).to(device)
    raw = torch.norm(z.unsqueeze(1) - neighbors, dim=2).mean(dim=1)
    raw.sum().backward()
    return np.abs(fa_t.grad.detach().cpu().numpy()).mean(axis=(1, 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tokamark-dir",
        default=os.environ.get("TOKAMARK_ROOT", ""),
        required="TOKAMARK_ROOT" not in os.environ,
    )
    ap.add_argument("--exp-dir", default="outputs/mast_parco")
    ap.add_argument("--seed", type=int, default=20260831)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = os.path.join(args.exp_dir, "dynamics")
    os.makedirs(out_dir, exist_ok=True)
    paths = TokaMarkPaths.from_root(args.tokamark_dir)
    device = torch.device(args.device)

    df = load_task2_valid_shots(paths)
    train_shots = df[df["train"]]["shot_id"].astype(int).tolist()
    val_shots = df[df["val"]]["shot_id"].astype(int).tolist()
    rng = np.random.default_rng(args.seed)
    if len(train_shots) > N_TRAIN_SHOTS:
        train_shots = sorted(rng.choice(train_shots, N_TRAIN_SHOTS, replace=False).tolist())
    if len(val_shots) > N_VAL_SHOTS:
        val_shots = sorted(rng.choice(val_shots, N_VAL_SHOTS, replace=False).tolist())

    cache = ShotCache(paths.zarr_dir)
    state_arrays = [interpolate_short_gaps(cache.state_actuator(s)[0]) for s in train_shots]
    act_arrays = [interpolate_short_gaps(cache.state_actuator(s)[1]) for s in train_shots]
    state_norm = RobustNormalizer.fit_from_arrays(state_arrays, channel_names=STATE_CHANNEL_NAMES)
    act_norm = RobustNormalizer.fit_from_arrays(act_arrays, channel_names=ACTUATOR_CHANNEL_NAMES)
    state_norm.save(os.path.join(out_dir, "state_normalizer"))
    act_norm.save(os.path.join(out_dir, "actuator_normalizer"))

    hs, ha, fa, ts, _ = _build_windows(train_shots, cache, state_norm, act_norm, MAX_ORIGINS_TRAIN)
    vhs, vha, vfa, vts, vsids = _build_windows(val_shots, cache, state_norm, act_norm, MAX_ORIGINS_VAL)
    hist = np.concatenate([hs, ha], axis=2)
    vhist = np.concatenate([vhs, vha], axis=2)

    model = DynamicsForecaster()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(hist), torch.from_numpy(fa), torch.from_numpy(ts)),
        batch_size=128,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(vhist), torch.from_numpy(vfa), torch.from_numpy(vts)),
        batch_size=128,
        shuffle=False,
    )
    tcfg = TrainConfig(batch_size=128, learning_rate=1e-3, epochs=20, patience=5, seed=args.seed)
    t1 = time.time()
    meta = train_dynamics(model, train_loader, val_loader, tcfg, out_dir, device)
    train_time = time.time() - t1
    model.load_state_dict(torch.load(meta["best_checkpoint"], map_location=device)["model_state_dict"])
    model = model.to(device).eval()

    pred = _predict_batched(model, vhist, vfa, device)
    persist, linear = _baselines(vhist, FORECAST)
    mae_m = np.abs(pred - vts).mean(axis=(1, 2))
    mae_p = np.abs(persist - vts).mean(axis=(1, 2))
    mae_l = np.abs(linear - vts).mean(axis=(1, 2))

    uniq_sids = np.unique(vsids)
    sm_m = np.array([mae_m[vsids == s].mean() for s in uniq_sids])
    sm_p = np.array([mae_p[vsids == s].mean() for s in uniq_sids])
    sm_l = np.array([mae_l[vsids == s].mean() for s in uniq_sids])
    mp_mean, mp_lo, mp_hi = _paired_mean_ci(sm_m - sm_p)
    ml_mean, ml_lo, ml_hi = _paired_mean_ci(sm_m - sm_l)

    held = np.repeat(vha[:, -1:, :], FORECAST, axis=1)
    pred_held = _predict_batched(model, vhist, held, device)
    perm = np.random.default_rng(args.seed).permutation(len(vfa))
    pred_shuf = _predict_batched(model, vhist, vfa[perm], device)
    mae_h = np.abs(pred_held - vts).mean(axis=(1, 2))
    mae_s = np.abs(pred_shuf - vts).mean(axis=(1, 2))
    fh_mean, fh_lo, fh_hi = _paired_mean_ci(mae_m - mae_h)
    fs_mean, fs_lo, fs_hi = _paired_mean_ci(mae_m - mae_s)

    horizon = {}
    for h, label in [(2, "10ms"), (5, "25ms"), (10, "50ms")]:
        horizon[label] = {
            "model": float(np.abs(pred[:, h - 1, :] - vts[:, h - 1, :]).mean()),
            "persistence": float(np.abs(persist[:, h - 1, :] - vts[:, h - 1, :]).mean()),
            "linear": float(np.abs(linear[:, h - 1, :] - vts[:, h - 1, :]).mean()),
        }

    pred_phys = state_norm.inverse_transform(pred)
    vts_phys = state_norm.inverse_transform(vts)
    phys_per_ch = np.abs(pred_phys - vts_phys).mean(axis=(0, 1))

    metrics = {
        "n_train_shots": len(train_shots),
        "n_val_shots": len(val_shots),
        "n_train_windows": int(len(hs)),
        "n_val_windows": int(len(vhs)),
        "best_epoch_val_loss": meta["best_val_loss"],
        "train_wall_time_s": round(train_time, 1),
        "shot_balanced_normalized_mae": {
            "model": float(sm_m.mean()),
            "persistence": float(sm_p.mean()),
            "linear": float(sm_l.mean()),
        },
        "model_vs_persistence_paired": {"mean_diff": mp_mean, "ci95_low": mp_lo, "ci95_high": mp_hi},
        "model_vs_linear_paired": {"mean_diff": ml_mean, "ci95_low": ml_lo, "ci95_high": ml_hi},
        "horizon_mae": horizon,
        "physical_mae": {
            "median_channel_mae": float(np.median(phys_per_ch)),
            "ip_mae": float(phys_per_ch[STATE_IP_INDEX]),
        },
        "control_dependence_normalized_mae": {
            "factual": float(mae_m.mean()),
            "held": float(mae_h.mean()),
            "shuffled": float(mae_s.mean()),
        },
        "factual_minus_held_paired": {"mean_diff": fh_mean, "ci95_low": fh_lo, "ci95_high": fh_hi},
        "factual_minus_shuffled_paired": {"mean_diff": fs_mean, "ci95_low": fs_lo, "ci95_high": fs_hi},
    }

    eval_ckpt = os.path.join(args.exp_dir, "evaluator", "best.pt")
    if os.path.exists(eval_ckpt):
        eval_model = TrajectoryAutoencoder()
        eval_model.load_state_dict(torch.load(eval_ckpt, map_location=device)["model_state_dict"])
        eval_model = eval_model.to(device).eval()
        eval_norm = RobustNormalizer.load(os.path.join(args.exp_dir, "evaluator", "normalizer"))
        bank = ReferenceBank.load(os.path.join(args.exp_dir, "evaluator", "reference_bank"))

        def _score_phys(arr_phys: np.ndarray) -> np.ndarray:
            scores = []
            with torch.no_grad():
                for b in range(0, len(arr_phys), 512):
                    x = eval_norm.transform(arr_phys[b : b + 512]).transpose(0, 2, 1).astype(np.float32)
                    z = eval_model.encoder(torch.from_numpy(x).to(device)).cpu().numpy()
                    scores.append(bank.knn_distance(z))
            return np.concatenate(scores)

        a_pred = _score_phys(pred_phys)
        a_obs = _score_phys(vts_phys)
        sp_shot = [float(np.median(a_pred[vsids == s])) for s in uniq_sids]
        so_shot = [float(np.median(a_obs[vsids == s])) for s in uniq_sids]
        rho, pval = stats.spearmanr(sp_shot, so_shot)
        gnorm = _actuator_gradient_norms(
            model,
            eval_model,
            state_norm,
            eval_norm,
            bank.latents.astype(np.float32),
            vhist[: min(256, len(vhist))],
            vfa[: min(256, len(vfa))],
            device,
        )
        metrics["abnormality_spearman"] = {
            "rho": float(rho),
            "p_value": float(pval),
            "n_shots": int(len(uniq_sids)),
        }
        metrics["actuator_gradient"] = {
            "median_norm": float(np.median(gnorm)),
            "max_norm": float(np.max(gnorm)),
            "all_finite": bool(np.isfinite(gnorm).all()),
            "fraction_nonzero": float((gnorm > 0).mean()),
        }

    with open(os.path.join(out_dir, "dynamics_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
