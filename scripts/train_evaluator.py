"""Train and evaluate the MAST normal-manifold trajectory autoencoder and reference bank."""
from __future__ import annotations

import argparse
import json
import os
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from parco_mast.channels import N_STATE_CHANNELS, STATE_CHANNEL_NAMES
from parco_mast.data import (
    FORECAST,
    RobustNormalizer,
    ShotCache,
    TokaMarkPaths,
    build_evaluator_windows,
    interpolate_short_gaps,
)
from parco_mast.evaluator import (
    AbnormalityEvaluator,
    CalibrationConfig,
    ReferenceBank,
    fit_calibration,
    shot_balanced_auroc,
    window_level_metrics,
)
from parco_mast.models import TrajectoryAutoencoder
from parco_mast.training import TrainConfig, set_seed, train_autoencoder

WINDOW_LEN = FORECAST
MAX_WINDOWS_PER_SHOT = 50
EXCLUDE_LAST = 10


class _ArrayDataset(Dataset):
    def __init__(self, arr: np.ndarray):
        self.arr = arr

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.arr[idx]


def _fit_state_normalizer(shot_ids: Sequence[int], cache: ShotCache) -> RobustNormalizer:
    arrays = [interpolate_short_gaps(cache.state_actuator(sid)[0]) for sid in shot_ids]
    return RobustNormalizer.fit_from_arrays(arrays, channel_names=STATE_CHANNEL_NAMES)


def _materialize_windows(
    shot_ids: Sequence[int], cache: ShotCache, normalizer: RobustNormalizer, max_per_shot: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    wins, sids, starts = [], [], []
    for sid in shot_ids:
        state = interpolate_short_gaps(cache.state_actuator(sid)[0])
        w, st = build_evaluator_windows(state, WINDOW_LEN, max_per_shot, EXCLUDE_LAST)
        if len(w) == 0:
            continue
        finite = np.isfinite(w).all(axis=(1, 2))
        w, st = w[finite], st[finite]
        if len(w) == 0:
            continue
        wins.append(normalizer.transform(w).transpose(0, 2, 1))
        sids.extend([int(sid)] * len(w))
        starts.extend(st.tolist())
    if not wins:
        return (
            np.empty((0, N_STATE_CHANNELS, WINDOW_LEN), dtype=np.float32),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        )
    return np.concatenate(wins, axis=0).astype(np.float32), np.array(sids), np.array(starts)


def _shot_medians(scores: np.ndarray, shot_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(shot_ids)
    return uniq, np.array([float(np.median(scores[shot_ids == s])) for s in uniq])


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
    out_dir = os.path.join(args.exp_dir, "evaluator")
    os.makedirs(out_dir, exist_ok=True)
    paths = TokaMarkPaths.from_root(args.tokamark_dir)

    cohort = pd.read_csv(os.path.join(args.exp_dir, "mast_conservative_normal_cohort.csv"))
    silver = pd.read_csv(os.path.join(args.exp_dir, "mast_silver_label_manifest.csv"))
    train_normal = cohort[cohort["original_split"] == "train"]["shot_id"].astype(int).tolist()
    val_normal = cohort[cohort["original_split"] == "val"]["shot_id"].astype(int).tolist()
    val_disruptive = (
        silver[(silver["original_split"] == "val") & (silver["silver_label"] == "disruptive")]["shot_id"]
        .astype(int)
        .tolist()
    )

    cache = ShotCache(paths.zarr_dir)
    normalizer = _fit_state_normalizer(train_normal, cache)
    normalizer.save(os.path.join(out_dir, "normalizer"))

    train_w, train_sid, train_start = _materialize_windows(
        train_normal, cache, normalizer, MAX_WINDOWS_PER_SHOT
    )
    valn_w, valn_sid, _ = _materialize_windows(val_normal, cache, normalizer, MAX_WINDOWS_PER_SHOT)
    vald_w, vald_sid, _ = _materialize_windows(val_disruptive, cache, normalizer, MAX_WINDOWS_PER_SHOT)

    model = TrajectoryAutoencoder()
    train_loader = DataLoader(_ArrayDataset(train_w), batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(_ArrayDataset(valn_w), batch_size=128, shuffle=False)
    tcfg = TrainConfig(batch_size=128, learning_rate=1e-3, epochs=20, patience=5, seed=args.seed)

    device = torch.device(args.device)
    meta = train_autoencoder(model, train_loader, val_loader, tcfg, out_dir, device)
    model.load_state_dict(torch.load(meta["best_checkpoint"], map_location=device)["model_state_dict"])
    model = model.to(device).eval()

    with torch.no_grad():
        latents = np.concatenate(
            [
                model.encoder(torch.from_numpy(train_w[b : b + 512]).to(device)).cpu().numpy()
                for b in range(0, len(train_w), 512)
            ],
            axis=0,
        )
    bank = ReferenceBank(latents, [str(s) for s in train_sid], train_start, k=10)
    bank.save(os.path.join(out_dir, "reference_bank"))

    ev = AbnormalityEvaluator(model, normalizer, bank, device)
    recon_n, latent_n = ev.score_batch(valn_w)
    recon_d, latent_d = ev.score_batch(vald_w)
    y_win = np.concatenate([np.zeros(len(valn_w)), np.ones(len(vald_w))])
    all_sids = np.concatenate([valn_sid, vald_sid])

    cal = fit_calibration(
        recon_n, latent_n, CalibrationConfig(weight_recon=0.5, weight_latent=0.5, crit_quantile=0.90)
    )
    cal.save(os.path.join(out_dir, "calibration.json"))

    equal = 0.5 * np.concatenate([cal.scale_recon(recon_n), cal.scale_recon(recon_d)]) + 0.5 * np.concatenate(
        [cal.scale_latent(latent_n), cal.scale_latent(latent_d)]
    )
    candidates = {
        "recon": np.concatenate([recon_n, recon_d]),
        "latent": np.concatenate([latent_n, latent_d]),
        "equal": equal,
    }

    val_normal_set = set(val_normal)
    win_metrics, shot_metrics = {}, {}
    for name, sc in candidates.items():
        win_metrics[name] = window_level_metrics(y_win, sc)
        sids_u, sscore = _shot_medians(sc, all_sids)
        y_shot = np.array([0.0 if int(s) in val_normal_set else 1.0 for s in sids_u])
        auroc, lo, hi = shot_balanced_auroc(y_shot, sscore)
        shot_metrics[name] = {"auroc": auroc, "ci95_low": lo, "ci95_high": hi, "n_shots": int(len(sids_u))}

    selected = max(shot_metrics, key=lambda k: shot_metrics[k]["auroc"])
    score_sel = candidates[selected]
    _, sscore_n = _shot_medians(score_sel[: len(valn_w)], valn_sid)
    _, sscore_d = _shot_medians(score_sel[len(valn_w) :], vald_sid)
    a_crit = float(np.quantile(sscore_n, 0.90))

    n_sub = min(len(valn_w), 5000)
    w_orig = valn_w[:n_sub]
    w_rev = w_orig[:, :, ::-1].copy()
    r_o, l_o = ev.score_batch(w_orig)
    r_c, l_c = ev.score_batch(w_rev)
    if selected == "recon":
        inc = r_c - r_o
    elif selected == "latent":
        inc = l_c - l_o
    else:
        inc = (0.5 * cal.scale_recon(r_c) + 0.5 * cal.scale_latent(l_c)) - (
            0.5 * cal.scale_recon(r_o) + 0.5 * cal.scale_latent(l_o)
        )

    metrics = {
        "train_normal_shots": len(train_normal),
        "val_normal_shots": len(val_normal),
        "val_disruptive_shots": len(val_disruptive),
        "n_train_windows": int(len(train_w)),
        "n_val_normal_windows": int(len(valn_w)),
        "n_val_disruptive_windows": int(len(vald_w)),
        "best_epoch_val_loss": meta["best_val_loss"],
        "window_metrics": win_metrics,
        "shot_balanced": shot_metrics,
        "selected_score": selected,
        "a_crit_shot_q90": a_crit,
        "val_normal_ftr": float((sscore_n > a_crit).mean()),
        "val_disruptive_coverage": float((sscore_d > a_crit).mean()),
        "temporal_corruption": {
            "n": int(n_sub),
            "median_increase": float(np.median(inc)),
            "fraction_positive": float((inc > 0).mean()),
        },
    }
    with open(os.path.join(out_dir, "evaluator_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
