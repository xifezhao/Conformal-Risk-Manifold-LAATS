"""3D prismatic urban buildings, ray-cast visibility, and fixed-center occlusion spheres.

Aligned with Section 4.4 (eq:occ_barriers_44) and Section 6.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class BuildingPrism:
    """Axis-aligned 3D urban building block [xmin, xmax] x [ymin, ymax] x [zmin, zmax]."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float

    @property
    def center(self) -> np.ndarray:
        return np.array(
            [0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax), 0.5 * (self.zmin + self.zmax)],
            dtype=np.float64,
        )

    def contains(self, p: np.ndarray, margin: float = 0.0) -> bool:
        return bool(
            (self.xmin - margin <= p[0] <= self.xmax + margin)
            and (self.ymin - margin <= p[1] <= self.ymax + margin)
            and (self.zmin - margin <= p[2] <= self.zmax + margin)
        )

    def segment_intersects(self, p0: np.ndarray, p1: np.ndarray) -> bool:
        """Slab-method ray-AABB intersection test for segment [p0, p1]."""
        d = p1 - p0
        tmin, tmax = 0.0, 1.0
        bmin = (self.xmin, self.ymin, self.zmin)
        bmax = (self.xmax, self.ymax, self.zmax)
        for i in range(3):
            if abs(d[i]) < 1e-12:
                if p0[i] < bmin[i] or p0[i] > bmax[i]:
                    return False
            else:
                inv = 1.0 / d[i]
                t1 = (bmin[i] - p0[i]) * inv
                t2 = (bmax[i] - p0[i]) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return False
        return True


@dataclass
class OcclusionSphere:
    """Fixed-center expanding 3D occlusion sphere primitive B(c_q, r_q(t))."""

    center: np.ndarray      # c_q in R^3 (fixed over [t_k, t_{k+1}), c_dot = c_ddot = 0)
    r_0: float              # initial blind-zone radius r_{q,0}
    r_eff: float            # r_q(t_k) = r_{q,0} + R_ego + R_intr (fixed reference scale r_{ref,q})
    v_expand: float         # r_dot_q = v_intr^max (m/s)


def is_line_of_sight_clear(
    p_ego: np.ndarray,
    p_target: np.ndarray,
    buildings: List[BuildingPrism],
) -> bool:
    """Return True if segment [p_ego, p_target] is not occluded by any building."""
    for b in buildings:
        if b.segment_intersects(p_ego, p_target):
            return False
    return True


def build_occlusion_spheres(
    p_ego: np.ndarray,
    v_ego: np.ndarray,
    buildings: List[BuildingPrism],
    r_ego: float,
    r_intr: float,
    v_intr_max: float,
    lookahead_dist: float = 48.0,
) -> List[OcclusionSphere]:
    """Conservatively cover shadowed building-corner blind zones with fixed-center spheres.

    For each building ahead of the ego aircraft within lookahead_dist, places a
    fixed-center sphere behind the building's leading shadowed corner at the ego's
    altitude layer so that emerging non-cooperative intruders are covered by eq:occ_barriers_44.
    """
    spheres: List[OcclusionSphere] = []
    if not buildings:
        return spheres

    heading = v_ego[:2]
    h_norm = float(np.linalg.norm(heading))
    h_dir = heading / h_norm if h_norm > 0.5 else np.array([1.0, 0.0], dtype=np.float64)

    for b in buildings:
        if p_ego[2] > b.zmax + 4.0:
            continue
        # Candidate corner immediately downstream of building along corridor (+x side)
        cx = b.xmax + 3.0
        # Pick the y-face closer to the ego corridor
        cy = b.ymin - 1.5 if p_ego[1] < b.ymin else (b.ymax + 1.5 if p_ego[1] > b.ymax else 0.5 * (b.ymin + b.ymax))
        # Shift center slightly into the shadowed region behind the building corner
        if p_ego[1] < b.ymin:
            shadow_center = np.array([cx, b.ymin + 2.5, float(np.clip(p_ego[2], b.zmin + 5.0, b.zmax - 2.0))], dtype=np.float64)
        else:
            shadow_center = np.array([cx, b.ymax - 2.5, float(np.clip(p_ego[2], b.zmin + 5.0, b.zmax - 2.0))], dtype=np.float64)

        rel = shadow_center - p_ego
        dist = float(np.linalg.norm(rel))
        if dist > lookahead_dist or dist < 1.0:
            continue
        # Only activate spheres ahead or abeam of the ego aircraft whose center is actually shadowed
        along = float(np.dot(rel[:2], h_dir))
        if along < -6.0:
            continue
        if not is_line_of_sight_clear(p_ego, shadow_center, [b]):
            r0 = 2.5
            r_eff = r0 + r_ego + r_intr
            # Ensure ego is outside the sphere center-radius or keep positive reference scale
            spheres.append(
                OcclusionSphere(
                    center=shadow_center,
                    r_0=r0,
                    r_eff=max(r_eff, 1.0),
                    v_expand=v_intr_max,
                )
            )
    return spheres
