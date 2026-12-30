"""6D wrench rotational admittance, anti-creep progress watchdog, and causal lift-torque diagnostics."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from reham.contracts import InertialLoadState
from reham.geometry import rotvec_to_mat
from .close_gate import EMPTY_GAP_M

OBSERVER_DAMPING_COARSE = 0.20
OBSERVER_DAMPING_FINE = 0.03
OBSERVER_MIN_SV = 0.05
TIPPING_TORQUE_THRESHOLD_NM = 0.35


def read_wrench_6d(
    rb,
    *,
    J: np.ndarray | None = None,
    observer_bias_tau: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read 6D world-frame arm-on-hand wrench `(force_3, torque_3, valid)`.

    Gracefully handles test mocks lacking `wrench()` or raising `RuntimeError` when
    F/T sensing is disabled. For native joint-torque observer drives (`sensorless=True`
    with unpatched `wrench()`), unmixes the coarse 0.20 Jacobian damping when `J` is
    well-conditioned so pure translational contact forces do not leak spurious torque.
    """
    fn = getattr(rb, "wrench", None)
    if not callable(fn):
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), False
    try:
        raw = fn()
    except RuntimeError:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), False
    if raw is None or not isinstance(raw, (tuple, list)) or len(raw) == 0:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), False
    f = np.asarray(raw[0], dtype=float).reshape(-1)[:3].copy()
    tau = (
        np.asarray(raw[1], dtype=float).reshape(-1)[:3].copy()
        if len(raw) >= 2 and raw[1] is not None
        else np.zeros(3, dtype=float)
    )
    if f.shape != (3,) or tau.shape != (3,) or not (np.isfinite(f).all() and np.isfinite(tau).all()):
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float), False

    unpatched_observer = (
        (bool(getattr(rb, "sensorless", False)) or hasattr(rb, "_tau_ext_ema"))
        and "wrench" not in getattr(rb, "__dict__", {})
        and J is not None
    )
    if unpatched_observer:
        J_mat = np.asarray(J, dtype=float)
        if J_mat.shape[0] == 6 and np.isfinite(J_mat).all():
            sv = np.linalg.svd(J_mat, compute_uv=False)
            if len(sv) == 6 and float(sv[-1]) >= OBSERVER_MIN_SV:
                jjt = J_mat @ J_mat.T
                w_obs = np.r_[f, tau]
                rhs = (jjt + (OBSERVER_DAMPING_COARSE ** 2) * np.eye(6)) @ w_obs
                if observer_bias_tau is not None:
                    b = np.asarray(observer_bias_tau, dtype=float).reshape(-1)
                    if b.shape == (J_mat.shape[1],) and np.isfinite(b).all():
                        rhs = rhs - J_mat @ b
                w_clean = np.linalg.solve(jjt + (OBSERVER_DAMPING_FINE ** 2) * np.eye(6), rhs)
                if np.isfinite(w_clean).all():
                    return w_clean[:3].copy(), w_clean[3:].copy(), True
    return f, tau, True


@dataclass(frozen=True)
class RotationalAdmittanceParams:
    """Parameters for bounded 6D rotational compliance during constrained contact."""
    deadband_nm: float = 0.45
    beta: float = 0.08
    k_tau: float = 0.04
    max_step_rad: float = 0.025
    max_norm_rad: float = 0.35
    damping_nm_s_per_rad: float = 0.30
    report_threshold_rad: float = 0.02


class RotationalAdmittanceController:
    """Bounded rotational compliance offset `dtheta_adm` relaxing `Rg_eff = rotvec_to_mat(dtheta_adm) @ Rg`.

    Sign convention:
      - `rb.wrench()[1]` reports world-frame arm-on-hand torque `tau` (`tau = -tau_ext_on_hand`).
      - To reduce external reaction torque during constrained extraction/insertion, `dtheta_adm`
        yields in the direction of external torque on the hand (`-dtau`).
    """

    def __init__(self, tau0_world: np.ndarray, params: RotationalAdmittanceParams | None = None):
        self.p = RotationalAdmittanceParams() if params is None else params
        self.tau0 = np.asarray(tau0_world, dtype=float)[:3].copy()
        self.dtheta_adm = np.zeros(3, dtype=float)
        self._prev_dtheta = np.zeros(3, dtype=float)
        self._staged: bool = False
        self.last_dtau_nm = np.zeros(3, dtype=float)
        self.last_dtau_perp_nm = np.zeros(3, dtype=float)
        self.rejected_ticks: int = 0

    @property
    def staged(self) -> bool:
        return self._staged

    @staticmethod
    def perpendicular_torque(dtau: np.ndarray, commanded_rotvec: np.ndarray) -> np.ndarray:
        tau = np.asarray(dtau, dtype=float)[:3]
        cmd = np.asarray(commanded_rotvec, dtype=float)[:3]
        norm = float(np.linalg.norm(cmd))
        if norm <= 1e-6:
            return tau.copy()
        u = cmd / norm
        return tau - float(tau @ u) * u

    def update(
        self,
        tau_now_world: np.ndarray,
        commanded_rotvec: np.ndarray,
        *,
        constrained: bool,
        omega_world: np.ndarray | None = None,
    ) -> np.ndarray:
        self._prev_dtheta = self.dtheta_adm.copy()
        self._staged = False
        dtau = np.asarray(tau_now_world, dtype=float)[:3] - self.tau0
        dtau_perp = self.perpendicular_torque(dtau, commanded_rotvec)
        self.last_dtau_nm = dtau
        self.last_dtau_perp_nm = dtau_perp

        decayed = (1.0 - self.p.beta) * self.dtheta_adm
        perp_mag = float(np.linalg.norm(dtau_perp))
        triggered = bool(constrained) or perp_mag > self.p.deadband_nm
        tau_src = dtau if constrained else dtau_perp
        mag = float(np.linalg.norm(tau_src))

        if triggered and mag > self.p.deadband_nm:
            # Yield with the external torque on the hand (-tau_src) beyond deadband.
            tau_eff = -tau_src * ((mag - self.p.deadband_nm) / mag)
            if omega_world is not None:
                omega = np.asarray(omega_world, dtype=float)[:3]
                if np.isfinite(omega).all():
                    tau_eff = tau_eff - self.p.damping_nm_s_per_rad * omega
            step = self.p.k_tau * tau_eff
            step_norm = float(np.linalg.norm(step))
            if step_norm > self.p.max_step_rad:
                step = step * (self.p.max_step_rad / step_norm)
            candidate = decayed + step
            self._staged = True
        else:
            candidate = decayed

        cand_norm = float(np.linalg.norm(candidate))
        if cand_norm > self.p.max_norm_rad:
            candidate = candidate * (self.p.max_norm_rad / cand_norm)
        self.dtheta_adm = candidate
        return self.dtheta_adm.copy()

    def rollback_step(self) -> np.ndarray:
        if self._staged:
            self.dtheta_adm = self._prev_dtheta.copy()
            self._staged = False
            self.rejected_ticks += 1
        return self.dtheta_adm.copy()

    def effective_rotation(self, Rg: np.ndarray) -> np.ndarray:
        R_base = np.asarray(Rg, dtype=float)
        if float(np.linalg.norm(self.dtheta_adm)) <= 1e-12:
            return R_base
        return rotvec_to_mat(self.dtheta_adm) @ R_base

    def detail_fields(self) -> dict:
        norm = float(np.linalg.norm(self.dtheta_adm))
        if norm >= self.p.report_threshold_rad:
            return {"torque_released_rad": round(norm, 4) + 0.0}
        return {}


@dataclass(frozen=True)
class CreepWatchdogParams:
    """Sliding-window progress thresholds for detecting low-progress contact creep."""
    window_steps: int = 40
    min_steps: int = 50
    min_progress_m: float = 0.006
    min_rot_reduction_rad: float = 0.04


class CreepProgressWatchdog:
    """Stop moving contact segments that creep `< 6 mm` and `< 0.04 rad` over 40 steps after `n >= 50`."""

    def __init__(self, params: CreepWatchdogParams | None = None):
        self.p = CreepWatchdogParams() if params is None else params
        self.history: deque[tuple[np.ndarray, float]] = deque(maxlen=self.p.window_steps + 1)

    def observe(self, n: int, p_now: np.ndarray, er_now: float, direction: np.ndarray) -> dict | None:
        pos = np.asarray(p_now, dtype=float)[:3].copy()
        err_rot = float(er_now)
        self.history.append((pos, err_rot))
        if int(n) < self.p.min_steps or len(self.history) <= self.p.window_steps:
            return None
        p_old, er_old = self.history[0]
        net_progress_m = float((pos - p_old) @ np.asarray(direction, dtype=float)[:3])
        rot_reduction_rad = float(er_old - err_rot)
        if net_progress_m < self.p.min_progress_m and rot_reduction_rad < self.p.min_rot_reduction_rad:
            return {
                "stall_cause": "low_progress_creep",
                "window_steps": int(self.p.window_steps),
                "window_progress_m": round(net_progress_m, 5) + 0.0,
                "window_rot_reduction_rad": round(rot_reduction_rad, 5) + 0.0,
            }
        return None


def compute_heavy_end_direction(
    dtau_world: np.ndarray,
    *,
    threshold_nm: float = TIPPING_TORQUE_THRESHOLD_NM,
) -> tuple[float, float, float] | None:
    """Compute horizontal unit vector from grip site toward the heavy/unsupported end of a lifted object.

    Derivation:
      - Let `r = p_com - p_site` be the vector from the grip site to the payload CoM, and `W = m * g > 0`.
      - Gravity exerts `[0, 0, -W]` on the object, so the arm exerts upward support force `df = [0, 0, +W]`
        and counter-torque `dtau = r x [0, 0, +W]` in `rb.wrench()` (arm-on-hand wrench).
      - Crossing world `+Z = [0, 0, 1]` with `dtau_xy` yields:
        `z_world x (r_xy x (W * z_world)) = +W * r_xy`,
        which points directly from the grip site toward the heavy CoM!
    """
    dtau = np.asarray(dtau_world, dtype=float)[:3]
    dtau_xy = np.array([dtau[0], dtau[1], 0.0], dtype=float)
    mag = float(np.linalg.norm(dtau_xy))
    if not np.isfinite(mag) or mag < float(threshold_nm):
        return None
    z_world = np.array([0.0, 0.0, 1.0], dtype=float)
    vec = np.cross(z_world, dtau_xy)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return None
    unit = vec / norm
    return (round(float(unit[0]), 4) + 0.0, round(float(unit[1]), 4) + 0.0, 0.0)


def compute_accel_scale(weight_n: float, gap_m: float, thin_hold: bool = False) -> float:
    w = max(0.0, float(weight_n))
    penalty = 0.20 if (float(gap_m) > 0.065 or bool(thin_hold)) else 0.0
    return float(np.clip(1.0 - 0.45 * (w / 10.0) - penalty, 0.35, 1.0))


def estimate_lift_load(
    f0_world: np.ndarray,
    tau0_world: np.ndarray,
    f_end_world: np.ndarray,
    tau_end_world: np.ndarray,
    *,
    gap_m: float,
    thin_hold: bool = False,
    held: bool = False,
    prev_state: InertialLoadState | None = None,
) -> tuple[InertialLoadState, dict]:
    """Estimate static payload weight, tipping moment, heavy-end direction, and dynamic `InertialLoadState`."""
    df = np.asarray(f_end_world, dtype=float)[:3] - np.asarray(f0_world, dtype=float)[:3]
    dtau = np.asarray(tau_end_world, dtype=float)[:3] - np.asarray(tau0_world, dtype=float)[:3]
    # Arm-on-hand upward support force increases by +W when lifting weight W against -Z gravity.
    weight_n = max(0.0, float(df[2]))
    heavy_dir = compute_heavy_end_direction(dtau)
    holding = bool(held or thin_hold or float(gap_m) > EMPTY_GAP_M)

    detail = {
        "estimated_weight_n": round(weight_n, 4) + 0.0,
        "torque_change_world_nm": [round(float(x), 4) + 0.0 for x in dtau],
    }
    if heavy_dir is not None:
        detail["heavy_end_dir_world"] = list(heavy_dir)

    eff_weight = weight_n
    eff_moment = (
        round(float(dtau[0]), 4) + 0.0,
        round(float(dtau[1]), 4) + 0.0,
        round(float(dtau[2]), 4) + 0.0,
    )
    eff_heavy = heavy_dir
    if (
        holding
        and prev_state is not None
        and prev_state.attached
        and prev_state.estimated_weight_n > eff_weight
    ):
        eff_weight = float(prev_state.estimated_weight_n)
        if eff_heavy is None and prev_state.heavy_end_dir_world is not None:
            eff_heavy = prev_state.heavy_end_dir_world
            eff_moment = prev_state.tipping_moment_world_nm

    scale = compute_accel_scale(eff_weight, gap_m, thin_hold) if holding else 1.0
    state = InertialLoadState(
        attached=holding,
        estimated_weight_n=round(eff_weight, 4) + 0.0 if holding else 0.0,
        grip_gap_m=round(float(gap_m), 5) + 0.0,
        thin_hold=bool(thin_hold),
        tipping_moment_world_nm=eff_moment if holding else (0.0, 0.0, 0.0),
        heavy_end_dir_world=eff_heavy if holding else None,
        accel_scale=round(scale, 4) + 0.0,
    )
    return state, detail
