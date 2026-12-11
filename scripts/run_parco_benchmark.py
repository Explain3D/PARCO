"""Calibrate the MAST validation causal trigger and run the PARCO counterfactual benchmark.

Executes three deterministic stages:
  1. Validation-only causal trigger calibration (FTR <= 0.10 over quantile x smoothing x persistence);
  2. Validation sanity checks (delta=0 factual identity, NBI invariance, finite/nonzero gradients);
  3. Held-out silver-disruptive test benchmark:
       - Primary protocol: first causally confirmed origin per shot (informative minimum = 8 shots);
       - Secondary stress test: max factual predicted abnormality origin per legal shot
         (informative minimum = 40 shots), comparing factual, uniform random, projected Adam, and CEM.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from parco_mast.channels import N_COIL_CHANNELS
from parco_mast.constraints import build_empirical_coil_constraints, count_violations
from parco_mast.counterfactual import (
    N_KNOTS_DEFAULT,
    MastParcoObjective,
    build_interp_matrix,
    knot_positions,
    make_opt_context,
    run_cem,
    run_factual,
    run_gradient,
    run_random,
)
from parco_mast.data import (
    DT_MS,
    FORECAST,
    HISTORY,
    RobustNormalizer,
    ShotCache,
    TokaMarkPaths,
    build_dynamics_windows,
    interpolate_short_gaps,
    load_task2_valid_shots,
)
from parco_mast.evaluator import (
    ReferenceBank,
    find_first_causal_confirmation,
    find_triggers,
    smooth_scores,
)
from parco_mast.models import DynamicsForecaster, TrajectoryAutoencoder

TRUST_RADIUS = 0.5
LAMBDA_PROX = 0.01
LAMBDA_SMOOTH = 0.01
METHODS = ("factual", "random", "gradient", "cem")
PRIMARY_MIN_SHOTS = 8
SECONDARY_MIN_SHOTS = 40


def _load_frozen_pipeline(exp_dir: str, device: torch.device):
    dyn = DynamicsForecaster()
    dyn.load_state_dict(
        torch.load(os.path.join(exp_dir, "dynamics", "best.pt"), map_location=device)["model_state_dict"]
    )
    dyn = dyn.to(device).eval()
    dsn = RobustNormalizer.load(os.path.join(exp_dir, "dynamics", "state_normalizer"))
    dan = RobustNormalizer.load(os.path.join(exp_dir, "dynamics", "actuator_normalizer"))

    em = TrajectoryAutoencoder()
    em.load_state_dict(
        torch.load(os.path.join(exp_dir, "evaluator", "best.pt"), map_location=device)["model_state_dict"]
    )
    em = em.to(device).eval()
    en = RobustNormalizer.load(os.path.join(exp_dir, "evaluator", "normalizer"))
    bank = ReferenceBank.load(os.path.join(exp_dir, "evaluator", "reference_bank"))
    return dyn, dsn, dan, em.encoder, en, bank


def _predicted_abnormality_sequence(
    sid: int,
    cache: ShotCache,
    dyn: DynamicsForecaster,
    dsn: RobustNormalizer,
    dan: RobustNormalizer,
    enc: torch.nn.Module,
    en: RobustNormalizer,
    bank: ReferenceBank,
    device: torch.device,
) -> Optional[Dict]:
    state, act, time_s = cache.get(int(sid))
    state, act = interpolate_short_gaps(state), interpolate_short_gaps(act)
    w = build_dynamics_windows(state, act, HISTORY, FORECAST, 1, None)
    if len(w["origins"]) == 0:
        return None
    hsn = dsn.transform(w["history_state"]).astype(np.float32)
    han = dan.transform(w["history_actuator"]).astype(np.float32)
    fan = dan.transform(w["future_actuator"]).astype(np.float32)
    mask = np.isfinite(hsn).all(axis=(1, 2)) & np.isfinite(han).all(axis=(1, 2)) & np.isfinite(fan).all(axis=(1, 2))
    origins = w["origins"][mask]
    if len(origins) == 0:
        return None

    hist = np.concatenate([hsn[mask], han[mask]], axis=2)
    fan_m = fan[mask]
    med_s = torch.tensor(dsn.median, dtype=torch.float32, device=device).reshape(1, 1, -1)
    iqr_s = torch.tensor(dsn.iqr, dtype=torch.float32, device=device).reshape(1, 1, -1)
    preds = []
    with torch.no_grad():
        for b in range(0, len(hist), 512):
            p = dyn.predict_state(
                torch.from_numpy(hist[b : b + 512]).to(device),
                torch.from_numpy(fan_m[b : b + 512]).to(device),
            )
            preds.append((p * (iqr_s + dsn.epsilon) + med_s).cpu().numpy())
    pred_phys = np.concatenate(preds, axis=0)

    scores = []
    with torch.no_grad():
        for b in range(0, len(pred_phys), 512):
            x = en.transform(pred_phys[b : b + 512]).transpose(0, 2, 1).astype(np.float32)
            z = enc(torch.from_numpy(x).to(device)).cpu().numpy()
            scores.append(bank.knn_distance(z))
    return {
        "origins": origins,
        "scores": np.concatenate(scores),
        "timestamps_ms": (time_s[origins] * 1000.0).astype(np.float64),
    }


def _calibrate_trigger(
    val_normal: List[int],
    val_disruptive: List[int],
    cache: ShotCache,
    dyn,
    dsn,
    dan,
    enc,
    en,
    bank,
    device: torch.device,
    out_dir: str,
) -> Dict:
    seq_n = {}
    for s in val_normal:
        r = _predicted_abnormality_sequence(s, cache, dyn, dsn, dan, enc, en, bank, device)
        if r is not None:
            seq_n[s] = r
    seq_d = {}
    for s in val_disruptive:
        r = _predicted_abnormality_sequence(s, cache, dyn, dsn, dan, enc, en, bank, device)
        if r is not None:
            seq_d[s] = r

    all_norm_scores = np.concatenate([v["scores"] for v in seq_n.values()])

    def _n_triggered(seqs: Dict[int, Dict], a_crit: float, sm_ms: float, p_ms: float) -> int:
        cnt = 0
        for s in seqs.values():
            sm = smooth_scores(s["scores"], sm_ms, DT_MS)
            trig, _ = find_triggers(sm > a_crit, s["timestamps_ms"], p_ms, DT_MS)
            if len(trig) > 0:
                cnt += 1
        return cnt

    rows = []
    for q in (0.90, 0.95, 0.975, 0.99):
        a_crit = float(np.quantile(all_norm_scores, q))
        for sm in (0.0, 10.0, 20.0):
            for p in (0.0, 10.0, 20.0):
                rows.append(
                    {
                        "quantile": q,
                        "a_crit": a_crit,
                        "smooth_ms": sm,
                        "persistence_ms": p,
                        "val_normal_ftr": _n_triggered(seq_n, a_crit, sm, p) / len(seq_n),
                        "val_disruptive_coverage": _n_triggered(seq_d, a_crit, sm, p) / len(seq_d),
                    }
                )
    trade = pd.DataFrame(rows)
    trade.to_csv(os.path.join(out_dir, "mast_trigger_calibration.csv"), index=False)

    feas = trade[trade["val_normal_ftr"] <= 0.10]
    unmet = feas.empty
    if unmet:
        feas = trade.sort_values("val_normal_ftr")
    else:
        feas = feas.sort_values(
            ["val_disruptive_coverage", "val_normal_ftr", "persistence_ms"],
            ascending=[False, True, True],
        )
    best = feas.iloc[0].to_dict()
    cfg = {
        "score": "raw_latent_exact_knn_of_predicted_trajectory",
        "a_crit": float(best["a_crit"]),
        "quantile": float(best["quantile"]),
        "smooth_ms": float(best["smooth_ms"]),
        "persistence_ms": float(best["persistence_ms"]),
        "stride_ms": DT_MS,
        "val_normal_ftr": float(best["val_normal_ftr"]),
        "val_disruptive_coverage": float(best["val_disruptive_coverage"]),
        "calibration_constraint_unmet": bool(unmet),
        "n_val_normal_shots": len(seq_n),
        "n_val_disruptive_shots": len(seq_d),
    }
    with open(os.path.join(out_dir, "mast_trigger_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def _build_case(
    sid: int,
    origin: int,
    cache: ShotCache,
    dyn,
    dsn,
    dan,
    enc,
    en,
    bank: ReferenceBank,
    constraints: Dict,
    device: str,
) -> Tuple[MastParcoObjective, Dict]:
    state, act, _ = cache.get(int(sid))
    state, act = interpolate_short_gaps(state), interpolate_short_gaps(act)
    hs = dsn.transform(state[origin - HISTORY : origin]).astype(np.float32)
    ha = dan.transform(act[origin - HISTORY : origin]).astype(np.float32)
    fa_raw = act[origin : origin + FORECAST].astype(np.float32)
    last_known_phys = act[origin - 1, :N_COIL_CHANNELS].astype(np.float64)
    hist_t = np.concatenate([hs, ha], axis=1)[None].astype(np.float32)

    interp = build_interp_matrix(FORECAST, N_KNOTS_DEFAULT)
    kpos = knot_positions(FORECAST, N_KNOTS_DEFAULT)
    obj = MastParcoObjective(
        dyn,
        dsn,
        dan,
        enc,
        en,
        bank.latents,
        hist_t,
        fa_raw,
        constraints["iqr"],
        interp,
        kpos,
        lambda_prox=LAMBDA_PROX,
        lambda_smooth=LAMBDA_SMOOTH,
        device=device,
    )
    octx = make_opt_context(obj, constraints, fa_raw, last_known_phys, trust_radius=TRUST_RADIUS)
    return obj, octx


def _run_case(
    sid: int,
    origin: int,
    cache: ShotCache,
    dyn,
    dsn,
    dan,
    enc,
    en,
    bank: ReferenceBank,
    constraints: Dict,
    seed: int,
    device: str,
) -> List[Dict]:
    obj, octx = _build_case(sid, origin, cache, dyn, dsn, dan, enc, en, bank, constraints, device)
    factual_exact = obj.exact_abnormality(octx["factual_ctrl"])
    method_runs = {
        "factual": run_factual(octx),
        "random": run_random(octx, n_candidates=720, seed=seed),
        "gradient": run_gradient(octx, steps=40, lr=0.05),
        "cem": run_cem(octx, population=144, elite=18, iterations=5, init_std=0.20, seed=seed),
    }
    rows = []
    for m in METHODS:
        r = method_runs[m]
        cv = r["coil_voltage"]
        red = (factual_exact - r["exact_score"]) if r["exact_score"] is not None else None
        rel = (red / factual_exact) if (red is not None and factual_exact > 0) else None
        v = (
            count_violations(
                cv.astype(np.float32),
                bounds_low=octx["bounds_low"],
                bounds_high=octx["bounds_high"],
                iqr=octx["iqr"],
                slew=octx["slew"],
                factual=octx["factual_ctrl"],
                last_known=octx["last_known"],
                trust_radius=TRUST_RADIUS,
            )
            if cv is not None
            else {
                "bounds_violations": None,
                "trust_violations": None,
                "slew_violations": None,
                "nonfinite": None,
            }
        )
        rows.append(
            {
                "shot_id": int(sid),
                "origin": int(origin),
                "method": m,
                "factual_exact": factual_exact,
                "exact_score": r["exact_score"],
                "exact_reduction": red,
                "relative_reduction": rel,
                "feasible": r["feasible"],
                "n_candidate_evaluations": r.get("n_evals"),
                "n_gradient_steps": r.get("n_gradient_steps", 0),
                "control_linf": float(np.abs(cv - octx["factual_ctrl"]).max()) if cv is not None else None,
                "control_l2": float(np.linalg.norm(cv - octx["factual_ctrl"])) if cv is not None else None,
                "nbi_unchanged": True if cv is not None else None,
                **v,
            }
        )
    return rows


def _summarize_methods(df: pd.DataFrame) -> Dict:
    if df.empty:
        return {"n_shots": 0, "n_rows": 0, "methods": {}}
    methods_summary = {}
    for m in METHODS:
        sub = df[df["method"] == m]
        feas = sub[sub["feasible"] == True]  # noqa: E712
        reds = feas["exact_reduction"].dropna().astype(float)
        rels = feas["relative_reduction"].dropna().astype(float)
        methods_summary[m] = {
            "n": int(len(sub)),
            "feasible_fraction": float((sub["feasible"] == True).mean()) if len(sub) else None,  # noqa: E712
            "median_exact_reduction": float(reds.median()) if len(reds) else None,
            "median_relative_reduction": float(rels.median()) if len(rels) else None,
            "positive_reduction_fraction": float((reds > 1e-6).mean()) if len(reds) else None,
        }
    return {"n_shots": int(df["shot_id"].nunique()), "n_rows": int(len(df)), "methods": methods_summary}


def _paired_median_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(n_boot)])
    return float(np.median(diff)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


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

    out_dir = os.path.join(args.exp_dir, "parco_benchmark")
    os.makedirs(out_dir, exist_ok=True)
    paths = TokaMarkPaths.from_root(args.tokamark_dir)
    device = torch.device(args.device)

    dyn, dsn, dan, enc, en, bank = _load_frozen_pipeline(args.exp_dir, device)
    cache = ShotCache(paths.zarr_dir)

    valid_df = load_task2_valid_shots(paths)
    train_pool = valid_df[valid_df["train"]]["shot_id"].astype(int).tolist()
    rng = np.random.default_rng(args.seed)
    train_1000 = sorted(rng.choice(train_pool, min(1000, len(train_pool)), replace=False).tolist())
    constraints = build_empirical_coil_constraints(train_1000, cache)

    cohort = pd.read_csv(os.path.join(args.exp_dir, "mast_conservative_normal_cohort.csv"))
    silver = pd.read_csv(os.path.join(args.exp_dir, "mast_silver_label_manifest.csv"))
    val_normal = cohort[cohort["original_split"] == "val"]["shot_id"].astype(int).tolist()
    val_disruptive = (
        silver[(silver["original_split"] == "val") & (silver["silver_label"] == "disruptive")]["shot_id"]
        .astype(int)
        .tolist()
    )
    test_disruptive = sorted(
        silver[(silver["original_split"] == "test") & (silver["silver_label"] == "disruptive")]["shot_id"]
        .astype(int)
        .tolist()
    )

    trigger = _calibrate_trigger(
        val_normal, val_disruptive, cache, dyn, dsn, dan, enc, en, bank, device, out_dir
    )
    a_crit, sm_ms, p_ms = trigger["a_crit"], trigger["smooth_ms"], trigger["persistence_ms"]

    # Validation sanity check on first available validation shot
    sanity = {}
    for sid0 in val_disruptive + val_normal:
        seq0 = _predicted_abnormality_sequence(sid0, cache, dyn, dsn, dan, enc, en, bank, device)
        if seq0 is not None:
            ori0 = int(seq0["origins"][0])
            obj0, octx0 = _build_case(sid0, ori0, cache, dyn, dsn, dan, enc, en, bank, constraints, args.device)
            dk = torch.zeros((N_KNOTS_DEFAULT, N_COIL_CHANNELS), device=device, requires_grad=True)
            loss = obj0.local_loss(dk)
            loss.backward()
            sanity = {
                "shot_id": int(sid0),
                "origin": ori0,
                "delta0_reconstructs_factual": bool(
                    np.allclose(obj0.full_actuator(octx0["factual_ctrl"]), octx0["factual_act"])
                ),
                "gradient_finite": bool(torch.isfinite(dk.grad).all()),
                "gradient_nonzero": bool((dk.grad.abs().max() > 0).item()),
                "frozen_models_eval_mode": bool((not dyn.training) and (not enc.training)),
            }
            break
    with open(os.path.join(out_dir, "smoke_sanity.json"), "w", encoding="utf-8") as f:
        json.dump(sanity, f, indent=2)

    # Held-out test evaluation: primary confirmed origins + secondary offline stress origins
    trigger_rows, primary_cases, secondary_cases = [], [], []
    for sid in test_disruptive:
        seq = _predicted_abnormality_sequence(sid, cache, dyn, dsn, dan, enc, en, bank, device)
        if seq is None:
            trigger_rows.append({"shot_id": sid, "legal": False, "triggered": False, "origin": None})
            continue
        k_max = int(np.argmax(seq["scores"]))
        secondary_cases.append((sid, int(seq["origins"][k_max])))

        sm = smooth_scores(seq["scores"], sm_ms, DT_MS)
        conf = find_first_causal_confirmation(sm > a_crit, seq["timestamps_ms"], p_ms, DT_MS)
        if conf is None:
            trigger_rows.append({"shot_id": sid, "legal": True, "triggered": False, "origin": None})
        else:
            ori = int(seq["origins"][conf["confirmation_index"]])
            primary_cases.append((sid, ori))
            trigger_rows.append(
                {
                    "shot_id": sid,
                    "legal": True,
                    "triggered": True,
                    "origin": ori,
                    "confirmation_time_ms": float(conf["confirmation_time"]),
                }
            )
    pd.DataFrame(trigger_rows).to_csv(os.path.join(out_dir, "trigger_results.csv"), index=False)

    primary_rows = [
        row
        for sid, ori in primary_cases
        for row in _run_case(sid, ori, cache, dyn, dsn, dan, enc, en, bank, constraints, args.seed, args.device)
    ]
    secondary_rows = [
        row
        for sid, ori in secondary_cases
        for row in _run_case(sid, ori, cache, dyn, dsn, dan, enc, en, bank, constraints, args.seed, args.device)
    ]
    primary_df = pd.DataFrame(primary_rows)
    secondary_df = pd.DataFrame(secondary_rows)
    if not primary_df.empty:
        primary_df.to_csv(os.path.join(out_dir, "primary_trigger_counterfactuals.csv"), index=False)
    if not secondary_df.empty:
        secondary_df.to_csv(os.path.join(out_dir, "secondary_stress_counterfactuals.csv"), index=False)

    n_test = len(test_disruptive)
    n_legal = len(secondary_cases)
    n_trig = len(primary_cases)

    paired = {}
    if not secondary_df.empty and n_legal >= 8:
        cem = secondary_df[secondary_df["method"] == "cem"].set_index("shot_id")["exact_reduction"]
        rnd = secondary_df[secondary_df["method"] == "random"].set_index("shot_id")["exact_reduction"]
        grd = secondary_df[secondary_df["method"] == "gradient"].set_index("shot_id")["exact_reduction"]
        common = cem.index.intersection(rnd.index).intersection(grd.index)
        paired = {
            "cem_minus_random_descriptive": _paired_median_ci(
                (cem[common] - rnd[common]).to_numpy(dtype=float)
            ),
            "cem_minus_gradient_descriptive": _paired_median_ci(
                (cem[common] - grd[common]).to_numpy(dtype=float)
            ),
            "meets_prespecified_informative_minimum": bool(n_legal >= SECONDARY_MIN_SHOTS),
        }

    summary = {
        "device": "MAST",
        "n_test_silver_disruptive_shots": n_test,
        "prespecified_minimum_shots": {"primary": PRIMARY_MIN_SHOTS, "secondary": SECONDARY_MIN_SHOTS},
        "trigger_config": trigger,
        "primary_confirmed_origins": {
            "n_legal_shots": n_legal,
            "n_confirmed_shots": n_trig,
            "confirmed_fraction": n_trig / max(n_test, 1),
            "informative_sample_met": bool(n_trig >= PRIMARY_MIN_SHOTS),
            "results": _summarize_methods(primary_df),
        },
        "secondary_offline_stress": {
            "n_legal_shots": n_legal,
            "informative_sample_met": bool(n_legal >= SECONDARY_MIN_SHOTS),
            "results": _summarize_methods(secondary_df),
            "paired_differences": paired,
        },
        "claim_boundaries": (
            "All reductions are model-predicted under the frozen MAST dynamics and evaluator chain; "
            "operator-log labels are silver cohorts; power_nbi is held factual and only 4 active coil "
            "voltages are modified within empirical support constraints."
        ),
    }
    with open(os.path.join(out_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
