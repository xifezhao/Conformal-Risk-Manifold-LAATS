"""Full-state continuous-time Split-Conformal calibration & Variants A--D ablation.

Aligned with Section 4.2 (eq:interp_pv, eq:interp_a, eq:conformal_score_42,
eq:exact_order_stat_42, eq:calibrated_tube_42) and Section 6.2 (eq:emp_cov_metric,
tab:conformal_ablation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.predictor.inference import FrozenFlowPredictor, PredictionOutput
from src.sim.dataset import SceneSample


@dataclass(frozen=True)
class InterpolationRemainders:
    """Deploy-time deterministic interpolation remainders (eq:interp_pv, eq:interp_a)."""

    delta_p: float   # (1/8) * dt^2 * a_err_max
    delta_v: float   # (1/8) * dt^2 * j_err_max
    delta_a: float   # (1/2) * dt * j_err_max  (jerk Lipschitz, no snap bound needed)

    @classmethod
    def from_params(cls, dt: float, a_err_max: float, j_err_max: float) -> "InterpolationRemainders":
        return cls(
            delta_p=0.125 * (dt ** 2) * a_err_max,
            delta_v=0.125 * (dt ** 2) * j_err_max,
            delta_a=0.5 * dt * j_err_max,
        )

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.delta_p, self.delta_v, self.delta_a)


def exact_order_statistic(scores: Sequence[float], alpha_cal: float) -> float:
    """Exact finite-sample Split-Conformal order statistic q_{1-alpha_cal} (eq:exact_order_stat_42)."""
    n_cal = len(scores)
    if n_cal == 0:
        return float("inf")
    k_cal = math.ceil((n_cal + 1) * (1.0 - alpha_cal))
    if k_cal > n_cal:
        return float("inf")
    k_cal = max(1, k_cal)
    sorted_scores = np.sort(np.asarray(scores, dtype=np.float64))
    return float(sorted_scores[k_cal - 1])


def interval_uniform_scale(sigma_ag: np.ndarray, j: int, h: int) -> np.ndarray:
    """sigma_bar_{j,h}^c = max(sigma_hat_{j,h}^c, sigma_hat_{j,h+1}^c) for c in {p,v,a}."""
    return np.maximum(sigma_ag[j, h, :], sigma_ag[j, h + 1, :])


def compute_scene_nonconformity_score(
    sample: SceneSample,
    pred: PredictionOutput,
    remainders: InterpolationRemainders,
    variant: str = "D",
    eval_horizon: int = 1,
) -> float:
    """Compute scene-level joint nonconformity score S_i (eq:conformal_score_42).

    Variants aligned with Section 6.2 (tab:conformal_ablation):
      - 'A': Position-only (discrete)
      - 'B': Pos + Vel (discrete)
      - 'C': Pos + Vel + Acc (discrete, Delta_int = 0)
      - 'D': Full-State Continuous Tube (proposed, with Delta_int^{p,v,a})
    """
    if variant == "A":
        channels = (0,)
        use_rem = False
    elif variant == "B":
        channels = (0, 1)
        use_rem = False
    elif variant == "C":
        channels = (0, 1, 2)
        use_rem = False
    elif variant == "D":
        channels = (0, 1, 2)
        use_rem = True
    else:
        raise ValueError(f"Unknown conformal variant: {variant}")

    rem_tuple = remainders.as_tuple() if use_rem else (0.0, 0.0, 0.0)
    h_max = min(eval_horizon, sample.agent_future.shape[1] - 1)
    selected = pred.selected_idx
    if not selected:
        return 0.0

    score_max = 0.0
    for j in selected:
        for h in range(h_max):
            sig_bar = interval_uniform_scale(pred.sigma_ag, j, h)
            for c_idx in channels:
                sl = slice(3 * c_idx, 3 * (c_idx + 1))
                e_h = float(np.linalg.norm(sample.agent_future[j, h, sl] - pred.mean_ag[j, h, sl]))
                e_h1 = float(np.linalg.norm(sample.agent_future[j, h + 1, sl] - pred.mean_ag[j, h + 1, sl]))
                num = max(e_h, e_h1) + rem_tuple[c_idx]
                ratio = num / max(float(sig_bar[c_idx]), 1e-9)
                if ratio > score_max:
                    score_max = ratio
    return score_max


def calibrate_predictor(
    predictor: FrozenFlowPredictor,
    cal_samples: List[SceneSample],
    remainders: InterpolationRemainders,
    alpha_cal: float = 0.05,
    variant: str = "D",
    eval_horizon: int = 1,
    base_seed: int = 42,
) -> Tuple[float, np.ndarray, List[PredictionOutput]]:
    """Run Stage 2 post-training Split-Conformal calibration on independent D_cal."""
    scores = []
    preds: List[PredictionOutput] = []
    for i, sample in enumerate(cal_samples):
        pred = predictor.predict(
            ego_state=sample.ego_state,
            ego_goal=sample.ego_goal,
            agent_hist=sample.agent_hist,
            agent_mask=sample.agent_mask,
            agent_dxy_dz=sample.agent_dxy_dz,
            seed=base_seed + i,
        )
        preds.append(pred)
        scores.append(
            compute_scene_nonconformity_score(
                sample=sample,
                pred=pred,
                remainders=remainders,
                variant=variant,
                eval_horizon=eval_horizon,
            )
        )
    q_val = exact_order_statistic(scores, alpha_cal)
    return q_val, np.asarray(scores, dtype=np.float64), preds


def audit_continuous_full_state_coverage(
    predictor: FrozenFlowPredictor,
    test_samples: List[SceneSample],
    q_val: float,
    base_seed: int = 10000,
    cached_preds: List[PredictionOutput] | None = None,
) -> Dict[str, float]:
    """Audit empirical continuous-time full-state (p,v,a) coverage over I_0 on 10x grid (eq:emp_cov_metric)."""
    covered_flags: List[float] = []
    mean_r0_p: List[float] = []

    for i, sample in enumerate(test_samples):
        if cached_preds is not None:
            pred = cached_preds[i]
        else:
            pred = predictor.predict(
                ego_state=sample.ego_state,
                ego_goal=sample.ego_goal,
                agent_hist=sample.agent_hist,
                agent_mask=sample.agent_mask,
                agent_dxy_dz=sample.agent_dxy_dz,
                seed=base_seed + i,
            )
        selected = pred.selected_idx
        if not selected:
            covered_flags.append(1.0)
            continue

        fine_steps = sample.agent_fine_i0.shape[1] - 1
        taus = np.linspace(0.0, 1.0, fine_steps + 1)
        scene_ok = True
        for j in selected:
            sig_bar = interval_uniform_scale(pred.sigma_ag, j, 0)  # (3,)
            radii = q_val * sig_bar
            mean_r0_p.append(float(radii[0]))

            y0 = pred.mean_ag[j, 0, :]
            y1 = pred.mean_ag[j, 1, :]
            for t_idx, lam in enumerate(taus):
                y_interp = (1.0 - lam) * y0 + lam * y1
                y_gt = sample.agent_fine_i0[j, t_idx, :]
                for c_idx in range(3):
                    sl = slice(3 * c_idx, 3 * (c_idx + 1))
                    err = float(np.linalg.norm(y_gt[sl] - y_interp[sl]))
                    if err > radii[c_idx] + 1e-9:
                        scene_ok = False
                        break
                if not scene_ok:
                    break
            if not scene_ok:
                break
        covered_flags.append(1.0 if scene_ok else 0.0)

    return {
        "cov_full_pct": 100.0 * float(np.mean(covered_flags)) if covered_flags else 100.0,
        "mean_r0_p": float(np.mean(mean_r0_p)) if mean_r0_p else 0.0,
        "n_test": float(len(test_samples)),
    }
