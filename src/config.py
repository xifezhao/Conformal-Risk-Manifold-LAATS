"""Configuration loader and typed parameter containers aligned with Appendix C."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class VehicleParams:
    name: str
    mass: float
    t_min: float
    t_max: float
    theta_max_deg: float
    t_dot_max: float
    omega_max: float
    v_xy_max: float
    v_z_min: float
    v_z_max: float
    d1: Tuple[float, float, float]
    d2: Tuple[float, float, float]
    r_ego: float
    d_xy: float
    d_z: float

    @property
    def theta_max_rad(self) -> float:
        return math.radians(self.theta_max_deg)

    @property
    def cos_theta_max(self) -> float:
        return math.cos(self.theta_max_rad)

    @property
    def tan_theta_max(self) -> float:
        return math.tan(self.theta_max_rad)

    @property
    def d1_vec(self) -> np.ndarray:
        return np.asarray(self.d1, dtype=np.float64)

    @property
    def d2_vec(self) -> np.ndarray:
        return np.asarray(self.d2, dtype=np.float64)

    @property
    def q_bar_diag(self) -> np.ndarray:
        return np.array([1.0 / (self.d_xy ** 2), 1.0 / (self.d_xy ** 2), 1.0 / (self.d_z ** 2)], dtype=np.float64)

    @property
    def lambda_max_q_bar(self) -> float:
        return 1.0 / (min(self.d_xy, self.d_z) ** 2)


@dataclass
class ExperimentConfig:
    raw: Dict[str, Any]
    uav: VehicleParams = field(init=False)
    evtol: VehicleParams = field(init=False)

    def __post_init__(self) -> None:
        self.uav = self._parse_vehicle(self.raw["vehicles"]["uav"])
        self.evtol = self._parse_vehicle(self.raw["vehicles"]["evtol"])

    @staticmethod
    def _parse_vehicle(d: Dict[str, Any]) -> VehicleParams:
        return VehicleParams(
            name=d["name"],
            mass=float(d["mass"]),
            t_min=float(d["t_min"]),
            t_max=float(d["t_max"]),
            theta_max_deg=float(d["theta_max_deg"]),
            t_dot_max=float(d["t_dot_max"]),
            omega_max=float(d["omega_max"]),
            v_xy_max=float(d["v_xy_max"]),
            v_z_min=float(d["v_z_min"]),
            v_z_max=float(d["v_z_max"]),
            d1=tuple(float(x) for x in d["d1"]),
            d2=tuple(float(x) for x in d["d2"]),
            r_ego=float(d["r_ego"]),
            d_xy=float(d["d_xy"]),
            d_z=float(d["d_z"]),
        )

    def get_vehicle(self, kind: str = "uav") -> VehicleParams:
        return self.uav if kind == "uav" else self.evtol

    @property
    def sim(self) -> Dict[str, Any]:
        return self.raw["simulation"]

    @property
    def wind(self) -> Dict[str, Any]:
        return self.raw["wind"]

    @property
    def pred(self) -> Dict[str, Any]:
        return self.raw["predictor"]

    @property
    def conf(self) -> Dict[str, Any]:
        return self.raw["conformal"]

    @property
    def safety(self) -> Dict[str, Any]:
        return self.raw["safety"]

    @property
    def qp(self) -> Dict[str, Any]:
        return self.raw["qp"]

    @property
    def exp(self) -> Dict[str, Any]:
        return self.raw["experiments"]


def load_config(smoke: bool = False, base_dir: Path | None = None) -> ExperimentConfig:
    """Load default.yaml and optionally merge smoke.yaml overrides."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[1]
    default_path = base_dir / "configs" / "default.yaml"
    with open(default_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if smoke:
        smoke_path = base_dir / "configs" / "smoke.yaml"
        with open(smoke_path, "r", encoding="utf-8") as f:
            smoke_cfg = yaml.safe_load(f)
        cfg = _deep_merge(cfg, smoke_cfg)
    return ExperimentConfig(raw=cfg)
