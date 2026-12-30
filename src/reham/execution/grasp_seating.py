"""Bilateral jaw-centering compliance during gripper closure."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .close_gate import EMPTY_GAP_M


@dataclass(frozen=True)
class JawCenteringParams:
    """Parameters for lateral jaw-centering compliance along the site +X closing axis."""
    f_deadband_n: float = 0.35
    gain_m_per_n: float = 0.004
    max_step_m: float = 0.002
    max_lead_m: float = 0.0025
    max_offset_m: float = 0.012
    min_gap_margin_m: float = 0.002
    open_gap_margin_m: float = 0.001
    reopen_latch_m: float = 0.00015
    report_threshold_m: float = 0.0005


def _normalize_axis(axis: np.ndarray, orthogonal_to: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(axis, dtype=float)[:3].copy()
    if orthogonal_to is not None:
        n_orth = np.asarray(orthogonal_to, dtype=float)[:3]
        orth_norm = float(np.linalg.norm(n_orth))
        if orth_norm > 1e-12:
            u_orth = n_orth / orth_norm
            v = v - float(v @ u_orth) * u_orth
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / norm


class JawCenteringController:
    """Lateral hand compliance along the jaw closing axis `R[:, 0]` during `set_gripper(close)`.

    Sign convention:
      - In site frame `(R, p) = rb.eef_pose()`, `+X = R[:, 0]` is the jaw-opening/closing axis
        (pads at `-0.5 * gap * R[:, 0]` and `+0.5 * gap * R[:, 0]`) and `+Z = R[:, 2]` is approach.
      - `rb.wrench()[0]` reports world-frame arm-on-hand force `f` (`f = -f_ext_on_hand`).
      - When the `+X` pad contacts a rigid/heavy object first while closing inward (along `-X`),
        the pad pushes the object in `-X` (`df @ R[:, 0] < 0`) and the object pushes the hand
        outward in `+X` (`f_ext_jaw = -df @ R[:, 0] > 0`). Yielding `u_jaw` along `f_ext_jaw`
        (`+X`, toward the contacting finger) relieves the premature contact force and centers
        both pads symmetrically on the object.
    """

    def __init__(
        self,
        open_gap_m: float,
        f0_world: np.ndarray,
        jaw_axis_world: np.ndarray,
        params: JawCenteringParams | None = None,
        *,
        approach_axis_world: np.ndarray | None = None,
    ):
        self.p = JawCenteringParams() if params is None else params
        self.open_gap = float(open_gap_m)
        self.f0 = np.asarray(f0_world, dtype=float)[:3].copy()
        self.jaw_axis = _normalize_axis(jaw_axis_world, orthogonal_to=approach_axis_world)
        self.u_jaw: float = 0.0
        self._prev_u_jaw: float = 0.0
        self._best_u_jaw: float = 0.0
        self._min_gap_m: float = float(open_gap_m)
        self._relief_sign: int = 0
        self._bilateral_latched: bool = False
        self._staged: bool = False
        self.last_f_jaw_n: float = 0.0
        self.last_step_m: float = 0.0
        self.rejected_ticks: int = 0

    @property
    def staged(self) -> bool:
        return self._staged

    @property
    def offset_world(self) -> np.ndarray:
        return self.u_jaw * self.jaw_axis

    def in_closing_window(self, gap_m: float, *, seated: bool = False) -> bool:
        if seated:
            return False
        low = EMPTY_GAP_M + self.p.min_gap_margin_m
        high = self.open_gap - self.p.open_gap_margin_m
        return low < float(gap_m) < high

    def _settle_excess_lead(self, p_proj: float | None) -> None:
        """Pull any unreached command lead back to the realized equilibrium without increasing excursion."""
        if p_proj is None or abs(self.u_jaw) <= 1e-12:
            return
        if self.u_jaw > 0.0 and p_proj < self.u_jaw - 0.0010:
            self.u_jaw = max(0.0, float(p_proj))
        elif self.u_jaw < 0.0 and p_proj > self.u_jaw + 0.0010:
            self.u_jaw = min(0.0, float(p_proj))

    def propose(
        self,
        gap_m: float,
        f_now_world: np.ndarray,
        jaw_axis_world: np.ndarray | None = None,
        *,
        approach_axis_world: np.ndarray | None = None,
        seated: bool = False,
        p_cur_world: np.ndarray | None = None,
        base_pg_world: np.ndarray | None = None,
        gap_flat: bool = False,
    ) -> float:
        """Compute one bounded lateral centering increment along `R[:, 0]`."""
        self._prev_u_jaw = self.u_jaw
        self._staged = False
        self.last_step_m = 0.0
        if jaw_axis_world is not None:
            self.jaw_axis = _normalize_axis(jaw_axis_world, orthogonal_to=approach_axis_world)

        p_proj: float | None = None
        if p_cur_world is not None and base_pg_world is not None:
            p_proj = float(
                (np.asarray(p_cur_world, dtype=float)[:3] - np.asarray(base_pg_world, dtype=float)[:3])
                @ self.jaw_axis
            )

        df = np.asarray(f_now_world, dtype=float)[:3] - self.f0
        f_jaw = float(df @ self.jaw_axis)
        self.last_f_jaw_n = f_jaw
        gap_val = float(gap_m)
        if (
            self._bilateral_latched
            or not self.in_closing_window(gap_val, seated=seated)
            or self.rejected_ticks >= 2
        ):
            if gap_flat:
                self._settle_excess_lead(p_proj)
            return self.u_jaw

        if self._relief_sign != 0:
            if gap_val >= self._min_gap_m + self.p.reopen_latch_m:
                # Zero-latency encoder latch: opposing pad contacted far wall and further shift began reopening gap.
                self.u_jaw = float(np.clip(self._best_u_jaw, -self.p.max_offset_m, self.p.max_offset_m))
                self._bilateral_latched = True
                return self.u_jaw
            if gap_val < self._min_gap_m:
                self._min_gap_m = gap_val
                self._best_u_jaw = p_proj if p_proj is not None else self.u_jaw

        # External reaction force on the hand points opposite to arm-on-hand force,
        # which is toward the contacting finger along jaw_axis.
        f_ext_jaw = -f_jaw
        if self._relief_sign != 0 and f_ext_jaw * self._relief_sign < -0.10:
            self._settle_excess_lead(p_proj)
            self._bilateral_latched = True
            return self.u_jaw
        if abs(f_jaw) <= self.p.f_deadband_n:
            if gap_flat:
                self._settle_excess_lead(p_proj)
            return self.u_jaw
        sign_now = 1 if f_ext_jaw > 0.0 else -1
        first_relief = self._relief_sign == 0
        if first_relief:
            self._relief_sign = sign_now
            self._min_gap_m = gap_val
        elif sign_now != self._relief_sign:
            self._settle_excess_lead(p_proj)
            self._bilateral_latched = True
            return self.u_jaw

        excess_n = abs(f_ext_jaw) - self.p.f_deadband_n
        step = math.copysign(min(self.p.max_step_m, self.p.gain_m_per_n * excess_n), f_ext_jaw)
        new_u = float(np.clip(self.u_jaw + step, -self.p.max_offset_m, self.p.max_offset_m))
        if p_proj is not None:
            new_u = float(np.clip(new_u, p_proj - self.p.max_lead_m, p_proj + self.p.max_lead_m))
            new_u = float(np.clip(new_u, -self.p.max_offset_m, self.p.max_offset_m))
        delta = new_u - self.u_jaw
        if abs(delta) > 1e-12:
            self.u_jaw = new_u
            if first_relief or gap_val <= self._min_gap_m:
                self._best_u_jaw = p_proj if p_proj is not None else new_u
            self.last_step_m = delta
            self._staged = True
        elif gap_flat:
            self._settle_excess_lead(p_proj)
            self._bilateral_latched = True
        return self.u_jaw

    def rollback_step(self) -> float:
        """Revert this tick's lateral shift when a collision or joint preview rejects it."""
        if self._staged:
            self.u_jaw = self._prev_u_jaw
            self.last_step_m = 0.0
            self._staged = False
            self.rejected_ticks += 1
        return self.u_jaw

    def compose_target(self, base_pg: np.ndarray) -> np.ndarray:
        return np.asarray(base_pg, dtype=float) + self.offset_world

    def detail_fields(self) -> dict:
        if abs(self.u_jaw) >= self.p.report_threshold_m:
            return {"jaw_centered_mm": round(1e3 * abs(self.u_jaw), 2) + 0.0}
        return {}
