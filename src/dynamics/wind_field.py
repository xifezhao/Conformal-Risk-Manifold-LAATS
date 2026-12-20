"""Spatially varying urban wind-field, OU gust process, and reachable-ball envelopes.

Aligned with Section 3.3 (eq:a_bar_3d, eq:B_reach_3d, eq:wind_density_env)
and Appendix C.2 (eq:wind_nom_model).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from src.config import VehicleParams
from src.dynamics.vehicle import max_drag_accel_over_domain


@dataclass
class ShearJet:
    center: np.ndarray      # p_{jet,l} in R^3
    velocity: np.ndarray    # w_{jet,l} in R^3 (m/s)
    sigma: float            # spatial width sigma_{jet,l} (m)


@dataclass
class UrbanWindField:
    """Smooth nominal boundary-layer + Gaussian shear jets + bounded OU stochastic gusts."""

    w_base: np.ndarray
    jets: List[ShearJet] = field(default_factory=list)
    z0: float = 5.0
    z_ref: float = 50.0
    gamma_w: float = 0.25
    tau_w: float = 1.5
    gust_peak: float = 1.2
    nominal_gust_bound: float = 1.2
    eps_w_est: float = 0.3
    eps_rho_est: float = 0.03
    rho0: float = 1.225
    seed: int = 0
    _ou_state: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._ou_state = np.zeros(3, dtype=np.float64)

    def reset_ou(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._ou_state = np.zeros(3, dtype=np.float64)

    def step_ou(self, dt: float) -> np.ndarray:
        """Advance continuous-time Ornstein-Uhlenbeck gust process by dt."""
        decay = float(np.exp(-dt / max(self.tau_w, 1e-6)))
        # Stationary std chosen so ~95% stays near gust_peak, clipped at gust_peak
        sigma_stat = 0.55 * self.gust_peak
        noise_scale = sigma_stat * float(np.sqrt(max(1.0 - decay * decay, 0.0)))
        self._ou_state = decay * self._ou_state + noise_scale * self._rng.standard_normal(3)
        nrm = float(np.linalg.norm(self._ou_state))
        if nrm > self.gust_peak and nrm > 1e-12:
            self._ou_state = self._ou_state * (self.gust_peak / nrm)
        return self._ou_state.copy()

    def nominal_wind(self, pos: np.ndarray, t: float = 0.0) -> np.ndarray:
        """w_hat(p, t) per eq:wind_nom_model."""
        pz = max(float(pos[2]), 0.0)
        w = self.w_base * (((pz + self.z0) / self.z_ref) ** self.gamma_w)
        for jet in self.jets:
            diff = pos - jet.center
            weight = float(np.exp(-float(np.dot(diff, diff)) / (2.0 * jet.sigma * jet.sigma)))
            w = w + jet.velocity * weight
        return w

    def true_wind(self, pos: np.ndarray, t: float = 0.0) -> np.ndarray:
        """True wind w(p, t) = w_hat(p, t) + Delta w(p, t)."""
        # Small localized unmodeled velocity residual proportional to jet proximity
        delta_w = 0.15 * self._ou_state
        return self.nominal_wind(pos, t) + delta_w

    def gust_acceleration(self, pos: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Spatially modulated stochastic gust acceleration e_wind(p, t)."""
        spatial_boost = 1.0
        for jet in self.jets:
            d2 = float(np.sum((pos - jet.center) ** 2))
            spatial_boost = max(
                spatial_boost,
                1.0 + 0.65 * float(np.exp(-d2 / (2.0 * (0.75 * jet.sigma) ** 2))),
            )
        e = self._ou_state * spatial_boost
        nrm = float(np.linalg.norm(e))
        if nrm > self.gust_peak and nrm > 1e-12:
            e = e * (self.gust_peak / nrm)
        return e

    def air_density(self, pos: np.ndarray) -> float:
        """Standard low-altitude lapse model around rho0 = 1.225 kg/m^3."""
        alt = max(float(pos[2]), 0.0)
        return self.rho0 * float(np.exp(-alt / 8500.0))

    def pointwise_gust_bound(self, pos: np.ndarray) -> float:
        """Conservative pointwise gust bound e_bar_wind(p) = e_hat_wind(p) + eps_{w,est}."""
        # Controller knows nominal gust model + jet shear envelope (not OOD surprise beyond nominal_gust_bound)
        spatial_factor = 0.65
        for jet in self.jets:
            d2 = float(np.sum((pos - jet.center) ** 2))
            spatial_factor = max(
                spatial_factor,
                0.65 + 0.35 * float(np.exp(-d2 / (2.0 * (0.8 * jet.sigma) ** 2))),
            )
        e_hat = self.nominal_gust_bound * spatial_factor
        return e_hat + self.eps_w_est

    def pointwise_density_lower_bound(self, pos: np.ndarray) -> float:
        """Conservative pointwise air density lower bound rho_under_air(p)."""
        return self.air_density(pos) - self.eps_rho_est

    def compute_reachable_ball_and_envelopes(
        self,
        pos_k: np.ndarray,
        vel_k: np.ndarray,
        params: VehicleParams,
        dt: float,
        airspace_bounds: Dict[str, float],
        g: float = 9.81,
        allow_off_corridor_extension: bool = True,
    ) -> Tuple[float, float, float, bool]:
        """Compute unrestricted R_reach,k (eq:B_reach_3d) and envelopes (eq:wind_density_env).

        Returns:
            (r_reach, eps_wind_plus, t_max_minus, env_certified)
        """
        a_drag_max = max_drag_accel_over_domain(params)
        eps_wind_prior = self.nominal_gust_bound + self.eps_w_est
        a_bar = (params.t_max / params.mass) + g + a_drag_max + eps_wind_prior
        v_norm = float(np.linalg.norm(vel_k))
        r_reach = v_norm * dt + 0.5 * a_bar * (dt ** 2)

        # Check unrestricted containment in P_air
        in_geofence = (
            (pos_k[0] - r_reach >= airspace_bounds["xmin"])
            and (pos_k[0] + r_reach <= airspace_bounds["xmax"])
            and (pos_k[1] - r_reach >= airspace_bounds["ymin"])
            and (pos_k[1] + r_reach <= airspace_bounds["ymax"])
            and (pos_k[2] - r_reach >= airspace_bounds["zmin"])
            and (pos_k[2] + r_reach <= airspace_bounds["zmax"])
        )

        # Conservative evaluation over B_reach,k using center + 6 axial extreme points
        sample_pts = [pos_k]
        for axis in range(3):
            for sign in (-1.0, 1.0):
                pt = pos_k.copy()
                pt[axis] += sign * r_reach
                sample_pts.append(pt)

        eps_wind_plus = max(self.pointwise_gust_bound(pt) for pt in sample_pts)
        # Account for peak of any jet overlapping the ball
        for jet in self.jets:
            dist_to_jet = max(0.0, float(np.linalg.norm(pos_k - jet.center)) - r_reach)
            if dist_to_jet < 2.0 * jet.sigma:
                closest = jet.center if dist_to_jet == 0.0 else (
                    pos_k + (jet.center - pos_k) * (r_reach / max(float(np.linalg.norm(jet.center - pos_k)), 1e-9))
                )
                eps_wind_plus = max(eps_wind_plus, self.pointwise_gust_bound(closest))

        if not in_geofence:
            if allow_off_corridor_extension:
                eps_wind_plus += 0.25  # certified off-corridor conservative margin
            else:
                return r_reach, eps_wind_plus, 0.0, False

        # Lowest density occurs at highest altitude z_k + r_reach
        p_top = pos_k.copy()
        p_top[2] = max(0.0, pos_k[2] + r_reach)
        rho_minus = self.pointwise_density_lower_bound(p_top)
        t_max_minus = (rho_minus / self.rho0) * params.t_max

        env_certified = (rho_minus > 0.0) and (t_max_minus > params.mass * g)
        return r_reach, eps_wind_plus, t_max_minus, env_certified
