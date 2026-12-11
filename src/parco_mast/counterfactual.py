"""MAST PARCO temporal knot parameterization, objective chain, and counterfactual solvers.

Optimizes the 4 ``pf_active-coil_voltage`` channels via 5 temporal knots linearly
interpolated over the 10-sample (50 ms) forecast horizon, while holding
``summary-power_nbi`` fixed at its factual values.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from .channels import N_COIL_CHANNELS
from .constraints import effective_constraints, project_feasible, project_feasible_batch
from .data import FORECAST

N_KNOTS_DEFAULT = 5


def knot_positions(horizon: int = FORECAST, n_knots: int = N_KNOTS_DEFAULT) -> np.ndarray:
    """Evenly spaced integer knot indices covering ``[0, horizon - 1]``."""
    return np.linspace(0, horizon - 1, n_knots).astype(int)


def build_interp_matrix(horizon: int = FORECAST, n_knots: int = N_KNOTS_DEFAULT) -> np.ndarray:
    """Piecewise-linear interpolation matrix ``B [horizon, n_knots]``."""
    pos = np.linspace(0, horizon - 1, n_knots)
    interp = np.zeros((horizon, n_knots), dtype=np.float32)
    for t in range(horizon):
        j = int(np.clip(int(np.searchsorted(pos, t, side="right")) - 1, 0, n_knots - 2))
        p0, p1 = pos[j], pos[j + 1]
        if p1 <= p0:
            interp[t, j] = 1.0
        else:
            w1 = (t - p0) / (p1 - p0)
            interp[t, j] = 1.0 - w1
            interp[t, j + 1] = w1
    return interp


class MastParcoObjective:
    """Frozen dynamics forecaster + normal-manifold evaluator chain for MAST."""

    def __init__(
        self,
        dyn: torch.nn.Module,
        dyn_state_norm,
        dyn_act_norm,
        eval_encoder: torch.nn.Module,
        eval_norm,
        bank_np: np.ndarray,
        hist_t: np.ndarray,
        factual_act_np: np.ndarray,
        iqr_cv: np.ndarray,
        interp: np.ndarray,
        knot_pos: np.ndarray,
        lambda_prox: float = 0.01,
        lambda_smooth: float = 0.01,
        k: int = 10,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dyn = dyn.to(self.device).eval()
        self.eval_encoder = eval_encoder.to(self.device).eval()
        self.dyn_state_norm = dyn_state_norm
        self.dyn_act_norm = dyn_act_norm
        self.eval_norm = eval_norm
        self.bank_np = np.asarray(bank_np, dtype=np.float32)
        self.k = int(k)

        self.hist_t = torch.from_numpy(np.asarray(hist_t, dtype=np.float32)).to(self.device)
        self.interp = torch.from_numpy(np.asarray(interp, dtype=np.float32)).to(self.device)
        self.knot_pos = knot_pos
        self.n_knots = int(interp.shape[1])
        self.lambda_prox = float(lambda_prox)
        self.lambda_smooth = float(lambda_smooth)

        factual_act_np = np.asarray(factual_act_np, dtype=np.float32)
        self.factual_act_np = factual_act_np
        self.factual_cv = torch.from_numpy(factual_act_np[:, :N_COIL_CHANNELS]).to(self.device)
        self.factual_nbi = torch.from_numpy(factual_act_np[:, N_COIL_CHANNELS:].copy()).to(self.device)
        self.iqr_cv = torch.from_numpy(np.asarray(iqr_cv, dtype=np.float32)).to(self.device)

        self.act_med = torch.from_numpy(dyn_act_norm.median.astype(np.float32)).to(self.device)
        self.act_iqr = torch.from_numpy(dyn_act_norm.iqr.astype(np.float32)).to(self.device)
        self.act_eps = float(dyn_act_norm.epsilon)
        self.state_med = torch.from_numpy(dyn_state_norm.median.astype(np.float32)).to(self.device)
        self.state_iqr = torch.from_numpy(dyn_state_norm.iqr.astype(np.float32)).to(self.device)
        self.state_eps = float(dyn_state_norm.epsilon)
        self.eval_med = torch.from_numpy(eval_norm.median.astype(np.float32)).to(self.device)
        self.eval_iqr = torch.from_numpy(eval_norm.iqr.astype(np.float32)).to(self.device)
        self.eval_eps = float(eval_norm.epsilon)
        self._nn: Optional[NearestNeighbors] = None

    def full_actuator(self, coil_voltage):
        """Concatenate candidate 4-channel coil voltage with frozen factual NBI power."""
        if isinstance(coil_voltage, torch.Tensor):
            return torch.cat([coil_voltage, self.factual_nbi], dim=-1)
        return np.concatenate([np.asarray(coil_voltage), self.factual_nbi.cpu().numpy()], axis=-1)

    def trajectory_from_actuator(self, act_t: torch.Tensor) -> torch.Tensor:
        """Map physical actuator batch ``[B, F, 5]`` to physical predicted states ``[B, F, 29]``."""
        act_n = (act_t - self.act_med) / (self.act_iqr + self.act_eps)
        traj_n = self.dyn.predict_state(self.hist_t.expand(act_t.shape[0], -1, -1), act_n)
        return traj_n * (self.state_iqr + self.state_eps) + self.state_med

    def _fit_nn(self) -> None:
        if self._nn is None:
            n_nb = min(self.k, len(self.bank_np))
            self._nn = NearestNeighbors(n_neighbors=n_nb, metric="euclidean").fit(self.bank_np)

    def raw_latent_batch(self, traj_phys_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = self.eval_norm.transform(traj_phys_np).transpose(0, 2, 1).astype(np.float32)
            z = self.eval_encoder(torch.from_numpy(x).to(self.device)).cpu().numpy()
        self._fit_nn()
        n_nb = min(self.k, len(self.bank_np))
        dist, _ = self._nn.kneighbors(z, n_neighbors=n_nb)
        return dist.mean(axis=1)

    def exact_abnormality(self, coil_voltage_np: np.ndarray) -> float:
        with torch.no_grad():
            full = (
                torch.from_numpy(self.full_actuator(coil_voltage_np).astype(np.float32))
                .to(self.device)
                .unsqueeze(0)
            )
            traj = self.trajectory_from_actuator(full).cpu().numpy()
        return float(self.raw_latent_batch(traj)[0])

    def exact_abnormality_batch(self, coil_voltage_batch: np.ndarray) -> np.ndarray:
        nbi_rep = np.repeat(self.factual_nbi.cpu().numpy()[None], len(coil_voltage_batch), axis=0)
        full = np.concatenate([coil_voltage_batch, nbi_rep], axis=2)
        with torch.no_grad():
            traj = self.trajectory_from_actuator(
                torch.from_numpy(full.astype(np.float32)).to(self.device)
            ).cpu().numpy()
        return self.raw_latent_batch(traj)

    def local_loss(self, delta_knots: torch.Tensor) -> torch.Tensor:
        """Piecewise-differentiable full-bank k-NN score plus proximity and roughness penalties."""
        delta_traj = self.interp @ delta_knots
        dnorm = delta_traj / (self.iqr_cv + 1e-6)
        prox = (dnorm ** 2).mean()
        d2 = dnorm[:-2] - 2.0 * dnorm[1:-1] + dnorm[2:]
        smooth = (d2 ** 2).mean()

        cv = self.factual_cv + delta_traj
        traj = self.trajectory_from_actuator(self.full_actuator(cv).unsqueeze(0))
        x = ((traj - self.eval_med) / (self.eval_iqr + self.eval_eps)).permute(0, 2, 1)
        z = self.eval_encoder(x)

        self._fit_nn()
        n_nb = min(self.k, len(self.bank_np))
        _, idx = self._nn.kneighbors(z.detach().cpu().numpy(), n_neighbors=n_nb)
        neighbors = torch.from_numpy(self.bank_np[idx]).to(self.device)
        raw = torch.norm(z.unsqueeze(1) - neighbors, dim=2).mean(dim=1).squeeze(0)
        return raw + self.lambda_prox * prox + self.lambda_smooth * smooth


def make_opt_context(
    obj: MastParcoObjective,
    global_constraints: Dict,
    factual_act: np.ndarray,
    last_known_phys: np.ndarray,
    trust_radius: float = 0.5,
) -> Dict:
    """Bundle objective, interpolation matrix, and per-case effective constraints."""
    factual_cv = np.asarray(factual_act[:, :N_COIL_CHANNELS], dtype=np.float32)
    eff = effective_constraints(
        global_constraints["bounds_low"],
        global_constraints["bounds_high"],
        global_constraints["slew"],
        factual_cv.astype(np.float64),
        np.asarray(last_known_phys, dtype=np.float64),
    )
    return {
        "obj": obj,
        "interp": obj.interp.cpu().numpy().astype(np.float32),
        "factual_ctrl": factual_cv,
        "factual_act": np.asarray(factual_act, dtype=np.float32),
        "iqr": np.asarray(global_constraints["iqr"], dtype=np.float32),
        "bounds_low": eff["low"].astype(np.float32),
        "bounds_high": eff["high"].astype(np.float32),
        "slew": eff["slew"].astype(np.float32),
        "last_known": np.asarray(last_known_phys, dtype=np.float32),
        "trust_radius": float(trust_radius),
        "expanded": eff,
    }


def _project(octx: Dict, u: np.ndarray) -> Optional[np.ndarray]:
    return project_feasible(
        u,
        bounds_low=octx["bounds_low"],
        bounds_high=octx["bounds_high"],
        iqr=octx["iqr"],
        slew=octx["slew"],
        factual=octx["factual_ctrl"],
        last_known=octx["last_known"],
        trust_radius=octx["trust_radius"],
    )


def _project_batch(octx: Dict, u: np.ndarray):
    return project_feasible_batch(
        u,
        bounds_low=octx["bounds_low"],
        bounds_high=octx["bounds_high"],
        iqr=octx["iqr"],
        slew=octx["slew"],
        factual=octx["factual_ctrl"],
        last_known=octx["last_known"],
        trust_radius=octx["trust_radius"],
    )


def _delta_to_cv_batch(octx: Dict, delta_batch: np.ndarray) -> np.ndarray:
    return octx["factual_ctrl"][None] + np.einsum("fk,bkc->bfc", octx["interp"], delta_batch).astype(np.float32)


def run_factual(octx: Dict) -> Dict:
    cv = octx["factual_ctrl"]
    return {
        "coil_voltage": cv,
        "exact_score": octx["obj"].exact_abnormality(cv),
        "n_evals": 1,
        "feasible": True,
    }


def run_random(octx: Dict, n_candidates: int = 720, seed: int = 0) -> Dict:
    t0 = time.time()
    obj: MastParcoObjective = octx["obj"]
    rng = np.random.default_rng(seed)
    trust = (octx["trust_radius"] * octx["iqr"]).astype(np.float32)
    delta = rng.uniform(-trust, trust, size=(n_candidates, obj.n_knots, N_COIL_CHANNELS)).astype(np.float32)
    cvs, feas = _project_batch(octx, _delta_to_cv_batch(octx, delta))
    n_infeas = int((~feas).sum())
    scores = np.full(n_candidates, np.inf)
    n_evals = 0
    if feas.any():
        scores[feas] = obj.exact_abnormality_batch(cvs[feas].astype(np.float32))
        n_evals = int(feas.sum())
    i = int(np.argmin(scores))
    if not feas[i] or not np.isfinite(scores[i]):
        return {
            "coil_voltage": None,
            "exact_score": None,
            "n_evals": n_evals,
            "feasible": False,
            "n_sampled": n_candidates,
            "n_infeasible": n_infeas,
            "wall_time_s": time.time() - t0,
        }
    return {
        "coil_voltage": cvs[i].astype(np.float32),
        "exact_score": float(scores[i]),
        "n_evals": n_evals,
        "feasible": True,
        "n_sampled": n_candidates,
        "n_infeasible": n_infeas,
        "wall_time_s": time.time() - t0,
    }


def run_gradient(octx: Dict, steps: int = 40, lr: float = 0.05) -> Dict:
    """Projected Adam over knot perturbations with pseudoinverse write-back."""
    t0 = time.time()
    obj: MastParcoObjective = octx["obj"]
    z = torch.zeros((obj.n_knots, N_COIL_CHANNELS), dtype=torch.float32, device=obj.device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    pinv = np.linalg.pinv(octx["interp"].astype(np.float64)).astype(np.float32)
    best_cv, best_exact = None, np.inf
    n_evals = 0

    for _ in range(steps):
        opt.zero_grad()
        loss = obj.local_loss(z)
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
        with torch.no_grad():
            dk = z.cpu().numpy().astype(np.float32)
        u_proj = _project(octx, octx["factual_ctrl"] + octx["interp"] @ dk)
        if u_proj is None:
            break
        dproj = (pinv @ (u_proj - octx["factual_ctrl"])).astype(np.float32)
        with torch.no_grad():
            z.copy_(torch.from_numpy(dproj).to(obj.device))
        ex = obj.exact_abnormality(u_proj)
        n_evals += 1
        if ex < best_exact:
            best_exact = ex
            best_cv = u_proj

    return {
        "coil_voltage": best_cv,
        "exact_score": float(best_exact) if best_cv is not None else None,
        "n_evals": n_evals,
        "n_gradient_steps": steps,
        "feasible": best_cv is not None,
        "wall_time_s": time.time() - t0,
    }


def run_cem(
    octx: Dict,
    population: int = 144,
    elite: int = 18,
    iterations: int = 5,
    init_std: float = 0.20,
    seed: int = 0,
) -> Dict:
    """Cross-Entropy Method over knot perturbations with exact repaired-candidate ranking."""
    t0 = time.time()
    obj: MastParcoObjective = octx["obj"]
    rng = np.random.default_rng(seed)
    mean_delta = np.zeros((obj.n_knots, N_COIL_CHANNELS), np.float32)
    std_delta = np.broadcast_to(
        (init_std * octx["iqr"]).astype(np.float32)[None], (obj.n_knots, N_COIL_CHANNELS)
    ).copy()
    best_cv, best_exact = None, np.inf
    n_evals, n_infeas = 0, 0

    for _ in range(iterations):
        samples = rng.normal(mean_delta, std_delta, size=(population, obj.n_knots, N_COIL_CHANNELS)).astype(
            np.float32
        )
        cvs, feas = _project_batch(octx, _delta_to_cv_batch(octx, samples))
        scores = np.full(population, np.inf)
        n_infeas += int((~feas).sum())
        if feas.any():
            scores[feas] = obj.exact_abnormality_batch(cvs[feas].astype(np.float32))
            n_evals += int(feas.sum())
        i = int(np.argmin(scores))
        if np.isfinite(scores[i]) and scores[i] < best_exact:
            best_exact = float(scores[i])
            best_cv = cvs[i].astype(np.float32)
        ei = np.argsort(scores)[:elite]
        ei = ei[np.isfinite(scores[ei])]
        if len(ei) > 0:
            mean_delta = samples[ei].mean(axis=0).astype(np.float32)
            std_delta = samples[ei].std(axis=0).astype(np.float32) + 1e-6

    return {
        "coil_voltage": best_cv,
        "exact_score": float(best_exact) if best_cv is not None else None,
        "n_evals": n_evals,
        "feasible": best_cv is not None,
        "n_sampled": population * iterations,
        "n_infeasible": n_infeas,
        "wall_time_s": time.time() - t0,
    }
