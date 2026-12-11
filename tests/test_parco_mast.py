"""Unit and synthetic end-to-end tests for the standalone MAST PARCO package."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from parco_mast.channels import (
    ACTUATOR_CHANNEL_NAMES,
    N_ACTUATOR_CHANNELS,
    N_COIL_CHANNELS,
    N_STATE_CHANNELS,
    STATE_CHANNEL_NAMES,
    validate_order,
)
from parco_mast.constraints import (
    count_violations,
    effective_constraints,
    project_feasible,
    project_feasible_batch,
)
from parco_mast.counterfactual import (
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
    FORECAST,
    HISTORY,
    RobustNormalizer,
    build_dynamics_windows,
    build_evaluator_windows,
    interpolate_short_gaps,
)
from parco_mast.evaluator import (
    Calibration,
    ReferenceBank,
    find_first_causal_confirmation,
    fit_calibration,
    smooth_scores,
)
from parco_mast.labels import apply_silver_label_rules, verify_three_way_disjointness
from parco_mast.models import DynamicsForecaster, TrajectoryAutoencoder

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_channel_layout() -> None:
    validate_order()
    assert N_STATE_CHANNELS == 29
    assert N_ACTUATOR_CHANNELS == 5
    assert N_COIL_CHANNELS == 4
    assert ACTUATOR_CHANNEL_NAMES[-1] == "summary-power_nbi"
    assert "summary-ip" in STATE_CHANNEL_NAMES


def test_gap_interpolation_and_windows(tmp_path: Path) -> None:
    x = np.ones((60, N_STATE_CHANNELS), dtype=np.float64)
    x[10:13, 0] = np.nan  # 3-sample internal gap -> interpolated
    x[20:27, 1] = np.nan  # 7-sample internal gap -> kept as NaN
    y = interpolate_short_gaps(x, max_gap=5)
    assert np.isfinite(y[10:13, 0]).all()
    assert np.isnan(y[20:27, 1]).all()

    state = np.random.default_rng(0).normal(size=(80, N_STATE_CHANNELS))
    act = np.random.default_rng(1).normal(size=(80, N_ACTUATOR_CHANNELS))
    dw = build_dynamics_windows(state, act, HISTORY, FORECAST, stride=1, max_origins=12)
    assert dw["history_state"].shape == (12, HISTORY, N_STATE_CHANNELS)
    assert dw["future_actuator"].shape == (12, FORECAST, N_ACTUATOR_CHANNELS)

    ew, starts = build_evaluator_windows(state, window_len=FORECAST, max_per_shot=15, exclude_last=10)
    assert ew.shape == (len(starts), FORECAST, N_STATE_CHANNELS)

    norm = RobustNormalizer.fit_from_arrays([state], channel_names=STATE_CHANNEL_NAMES)
    np.testing.assert_allclose(norm.inverse_transform(norm.transform(state)), state, rtol=1e-6, atol=1e-6)
    save_prefix = str(tmp_path / "norm")
    norm.save(save_prefix)
    loaded = RobustNormalizer.load(save_prefix)
    np.testing.assert_allclose(loaded.median, norm.median, rtol=1e-6, atol=1e-6)


def test_silver_labels_and_three_way_disjointness() -> None:
    with open(REPO_ROOT / "configs" / "mast_silver_label_rules.yaml", "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f)

    assert apply_silver_label_rules("Good shot, no disruption.", rules)[0] == "normal"
    assert apply_silver_label_rules("Plasma disrupted at 280 ms.", rules)[0] == "disruptive"
    assert apply_silver_label_rules("No disruption early, then disrupted at 0.31s.", rules)[0] == "ambiguous"
    assert apply_silver_label_rules("", rules)[0] == "unlabeled"

    manifest = pd.DataFrame(
        {
            "shot_id": [1, 2, 3, 4],
            "silver_label": ["normal", "disruptive", "unlabeled", "ambiguous"],
        }
    )
    verify_three_way_disjointness(manifest)


def test_models_causality_and_evaluator(tmp_path: Path) -> None:
    torch.manual_seed(0)
    ae = TrajectoryAutoencoder().eval()
    x = torch.randn(4, N_STATE_CHANNELS, FORECAST)
    x_hat, z = ae(x)
    assert x_hat.shape == (4, N_STATE_CHANNELS, FORECAST)
    assert z.shape == (4, 16)

    dyn = DynamicsForecaster().eval()
    # Give non-zero weights to the zero-initialized increment head to test strict causality
    with torch.no_grad():
        dyn.decoder.head.weight.normal_(0.0, 0.1)
    hist = torch.randn(2, HISTORY, N_STATE_CHANNELS + N_ACTUATOR_CHANNELS)
    ctrl_a = torch.randn(2, FORECAST, N_ACTUATOR_CHANNELS)
    ctrl_b = ctrl_a.clone()
    ctrl_b[:, 6:, :] += 5.0
    pred_a = dyn.predict_state(hist, ctrl_a)
    pred_b = dyn.predict_state(hist, ctrl_b)
    torch.testing.assert_close(pred_a[:, :6, :], pred_b[:, :6, :])
    assert not torch.allclose(pred_a[:, 6:, :], pred_b[:, 6:, :])

    bank = ReferenceBank(np.random.default_rng(2).normal(size=(25, 16)).astype(np.float32), [str(i) for i in range(25)], np.arange(25), k=5)
    bpath = str(tmp_path / "bank")
    bank.save(bpath)
    bank2 = ReferenceBank.load(bpath)
    np.testing.assert_allclose(bank.knn_distance(z.detach().numpy()), bank2.knn_distance(z.detach().numpy()))

    cal = fit_calibration(np.linspace(0.1, 1.0, 20), np.linspace(0.5, 2.5, 20))
    cpath = str(tmp_path / "cal.json")
    cal.save(cpath)
    assert np.isclose(Calibration.load(cpath).a_crit, cal.a_crit)

    sm = smooth_scores(np.array([0.0, 0.0, 3.0, 3.0]), smooth_ms=10.0, stride_ms=5.0)
    assert sm[1] == 0.0 and np.isclose(sm[2], 1.5)
    conf = find_first_causal_confirmation(
        np.array([False, True, True, True]), np.array([0.0, 5.0, 10.0, 15.0]), persistence_ms=10.0, stride_ms=5.0
    )
    assert conf is not None and conf["confirmation_index"] == 3


def test_feasibility_repair_and_parco_solvers() -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)

    interp = build_interp_matrix(FORECAST, 5)
    np.testing.assert_allclose(interp.sum(axis=1), np.ones(FORECAST), atol=1e-6)

    factual_act = rng.normal(0.0, 0.5, size=(FORECAST, N_ACTUATOR_CHANNELS)).astype(np.float32)
    factual_cv = factual_act[:, :N_COIL_CHANNELS]
    last_known = factual_cv[0] - 0.05
    global_constraints = {
        "bounds_low": np.full(N_COIL_CHANNELS, -2.0, dtype=np.float64),
        "bounds_high": np.full(N_COIL_CHANNELS, 2.0, dtype=np.float64),
        "iqr": np.full(N_COIL_CHANNELS, 1.0, dtype=np.float64),
        "slew": np.full(N_COIL_CHANNELS, 0.8, dtype=np.float64),
    }
    eff = effective_constraints(
        global_constraints["bounds_low"],
        global_constraints["bounds_high"],
        global_constraints["slew"],
        factual_cv,
        last_known,
    )

    wild = factual_cv + rng.normal(0.0, 5.0, size=factual_cv.shape).astype(np.float32)
    rep = project_feasible(
        wild,
        bounds_low=eff["low"],
        bounds_high=eff["high"],
        iqr=global_constraints["iqr"],
        slew=eff["slew"],
        factual=factual_cv,
        last_known=last_known,
        trust_radius=0.5,
    )
    assert rep is not None
    v = count_violations(
        rep,
        bounds_low=eff["low"],
        bounds_high=eff["high"],
        iqr=global_constraints["iqr"],
        slew=eff["slew"],
        factual=factual_cv,
        last_known=last_known,
        trust_radius=0.5,
    )
    assert sum(v.values()) == 0

    batch_wild = factual_cv[None] + rng.normal(0.0, 4.0, size=(8, FORECAST, N_COIL_CHANNELS)).astype(np.float32)
    _, feas_mask = project_feasible_batch(
        batch_wild,
        bounds_low=eff["low"],
        bounds_high=eff["high"],
        iqr=global_constraints["iqr"],
        slew=eff["slew"],
        factual=factual_cv,
        last_known=last_known,
        trust_radius=0.5,
    )
    assert feas_mask.all()

    dyn = DynamicsForecaster().eval()
    with torch.no_grad():
        dyn.decoder.head.weight.normal_(0.0, 0.1)
    ae = TrajectoryAutoencoder().eval()
    dsn = RobustNormalizer(np.zeros(N_STATE_CHANNELS), np.ones(N_STATE_CHANNELS))
    dan = RobustNormalizer(np.zeros(N_ACTUATOR_CHANNELS), np.ones(N_ACTUATOR_CHANNELS))
    en = RobustNormalizer(np.zeros(N_STATE_CHANNELS), np.ones(N_STATE_CHANNELS))
    bank_np = rng.normal(size=(30, 16)).astype(np.float32)
    hist_t = rng.normal(size=(1, HISTORY, N_STATE_CHANNELS + N_ACTUATOR_CHANNELS)).astype(np.float32)

    obj = MastParcoObjective(
        dyn,
        dsn,
        dan,
        ae.encoder,
        en,
        bank_np,
        hist_t,
        factual_act,
        global_constraints["iqr"],
        interp,
        knot_positions(FORECAST, 5),
        device="cpu",
    )
    octx = make_opt_context(obj, global_constraints, factual_act, last_known, trust_radius=0.5)

    dk = torch.zeros((5, N_COIL_CHANNELS), requires_grad=True)
    loss = obj.local_loss(dk)
    loss.backward()
    assert torch.isfinite(dk.grad).all() and dk.grad.abs().max() > 0
    np.testing.assert_allclose(obj.full_actuator(factual_cv)[:, N_COIL_CHANNELS:], factual_act[:, N_COIL_CHANNELS:])

    for res in (
        run_factual(octx),
        run_random(octx, n_candidates=32, seed=0),
        run_gradient(octx, steps=5, lr=0.05),
        run_cem(octx, population=16, elite=4, iterations=2, seed=0),
    ):
        assert res["feasible"] and res["coil_voltage"] is not None
        viol = count_violations(
            res["coil_voltage"],
            bounds_low=octx["bounds_low"],
            bounds_high=octx["bounds_high"],
            iqr=octx["iqr"],
            slew=octx["slew"],
            factual=octx["factual_ctrl"],
            last_known=octx["last_known"],
            trust_radius=0.5,
        )
        assert sum(viol.values()) == 0


def test_all_python_files_parse() -> None:
    for py_file in REPO_ROOT.rglob("*.py"):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
