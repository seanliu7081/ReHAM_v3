"""Shared robot-body clearance, joint-space routes and trajectory geometry."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from scipy.spatial.transform import Rotation

from reham.contracts import InertialLoadState
from reham.world.scene import NearField
from traceplan.contract import Timed
from traceplan.support import support_distance

# voxel clearance below which distances are recomputed exactly: up to the largest sphere (link, 23.6 mm) plus TRACE's
# largest margin (22.55 mm), so the conservative voxel value (up to ~1 voxel short) never decides a safety term
EXACT_BELOW = 0.06
LOAD_POINT_RADIUS = .004

DEFAULT_JOINT_VEL_MAX = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
DEFAULT_JOINT_ACC_MAX = (3.0, 3.0, 3.0, 3.0, 3.5, 3.5, 3.5)
S_RAMP_FRACTION = 0.15
S_RAMP_FLOOR = 0.25


@dataclass
class Attached:
    oid: int | None            # No scene exclusion for a pad-confirmed, unlabelled surface.
    pts_site: np.ndarray        # closed payload collision model (observed points + hull surface), grip-site frame
    bottom_site: float          # lowest payload point along world -z at grasp (site frame z)
    model_site: np.ndarray | None = None   # the observed points alone (the object's model after release)
    up_site: np.ndarray | None = None      # the object's up (world +z at grasp) in the grip-site frame (tilt terms)


def attached_exclusion(attached):
    oid = getattr(attached, "oid", None)
    return () if oid is None else (oid,)


def collision_surface(attached):
    return attached.pts_site


def load_identity(load):
    """Detect a changed owner or in-place collision-geometry update between decisions."""
    if load is None:
        return None
    if getattr(load, "pts_site", None) is None:
        return id(load)
    geometry = np.ascontiguousarray(collision_surface(load), dtype=np.float64)
    return id(load), getattr(load, "oid", None), geometry.shape, blake2b(geometry, digest_size=16).digest()


class Checker:
    def __init__(self, rm, scene, objects=None):
        self.rm = rm
        self.scene = scene
        self.objects = objects if objects is not None else {}
        self.attached: Attached | None = None
        self.pg = rm.points.group
        self.pr = rm.points.radius
        self.n_checks = 0
        self.near = NearField(lambda: self.scene, self.objects)
        self.free_near = None          # [(points, radius)]: unobserved space hugging these belongs to them

    def point_clearance(self, P, exclude=(), ignore_box=None, exact=True, unknown=True):
        """Clearance (m) of world points (...,3) to the scene (no point radius subtracted); unknown=False: unobserved
        space is not an obstacle."""
        if getattr(self.near, "gpu", None) is not None:
            return self.near.gpu.query(self.near, P, exclude, ignore_box, free_near=self.free_near,
                                       unknown=unknown, lookup=True, exact=exact)
        P = np.asarray(P, float)
        shp = P.shape[:-1]
        flat = P.reshape(-1, 3)
        c = self.scene.clearance(flat, tuple(exclude), include_unknown=unknown)
        if exact:
            m = (c < EXACT_BELOW) & self.scene.inside(self.scene.index(flat))   # outside the map stays blocked
            if m.any():
                c = c.astype(float)
                c[m] = self.near.distance(flat[m], exclude, ignore_box, free_near=self.free_near, unknown=unknown)
        return c.reshape(shp)

    def world_points(self, Q, finger=0.04):
        Q = np.atleast_2d(Q)
        qf = self.rm.full_q(Q[:, :7], finger)
        R, P = self.rm.fk(qf)
        if (samples := getattr(self.rm, "_collision_samples", None)) is not None and samples.points is self.rm.points:
            W = samples(R, P)
        else:
            out = []
            for bi, pts in enumerate(self.rm.points.local):
                if len(pts):
                    out.append(P[:, bi, None, :] + np.einsum("nij,kj->nki", R[:, bi], pts))
            W = np.concatenate(out, axis=1)
        att = None
        if self.attached is not None:
            Rs, ps = self.rm.site_pose(qf, R, P)
            att = ps[:, None, :] + np.einsum("nij,kj->nki", Rs, self.attached.pts_site)
        return W, att

    def clearance(self, Q, exclude=(), finger=0.04, dist=None, ignore_box=None, exact=True, unknown=True):
        """Per-config min clearance per group: dict(arm, palm, finger, payload) arrays (N,)."""
        self.n_checks += len(np.atleast_2d(Q))
        W, att = self.world_points(Q, finger)
        excl = tuple(exclude) + attached_exclusion(self.attached)
        if exact and dist is None:
            c = self.point_clearance(W, excl, ignore_box, unknown=unknown) - self.pr[None, :]
        else:
            c = self.scene.clearance(W, excl, dist, include_unknown=unknown) - self.pr[None, :]
        tz = self.scene.table_z
        # the table is a plane: sample spacing matters only half as much against it as against points
        cp = support_distance(W, tz, getattr(self.scene, "table_xy", None)) - 0.5 * self.pr[None, :] if tz is not None else None
        res = {}
        for g, name in ((0, "arm"), (1, "palm"), (2, "finger")):
            sel = self.pg == g
            res[name] = c[:, sel].min(axis=1) if sel.any() else np.full(len(c), 1.0)
            if cp is not None and sel.any():
                res["plane_" + name] = cp[:, sel].min(axis=1)
        if att is not None:
            if exact and dist is None:
                ca = self.point_clearance(att, excl, ignore_box, unknown=unknown) - LOAD_POINT_RADIUS
            else:
                ca = self.scene.clearance(att, excl, dist, include_unknown=unknown) - LOAD_POINT_RADIUS
            res["payload"] = ca.min(axis=1)
            if tz is not None:
                res["plane_payload"] = support_distance(att, tz, getattr(self.scene, "table_xy", None)).min(axis=1)
        return res

    def ok(self, Q, margins, exclude=(), finger=0.04, dist=None, ignore_box=None, unknown=True):
        c = self.clearance(Q, exclude, finger, dist, ignore_box, unknown=unknown)
        good = np.ones(len(np.atleast_2d(Q)), bool)
        for k, v in c.items():
            good &= v >= margins.get(k, margins.get("default", 0.02))
        return good, c

    def fine(self, Q, oids, finger=0.04):
        """Exact signed clearance to specific objects: dict group -> (N,) min distance."""
        W, att = self.world_points(Q, finger)
        N = W.shape[0]
        out = {"arm": np.full(N, np.inf), "palm": np.full(N, np.inf), "finger": np.full(N, np.inf),
               "payload": np.full(N, np.inf)}
        for oid in oids:
            obj = self.objects.get(oid)
            if obj is None or len(obj.points) == 0:
                continue
            flat = W.reshape(-1, 3)
            d = obj.signed_clearance(flat).reshape(N, -1) - self.pr[None, :]
            for g, name in ((0, "arm"), (1, "palm"), (2, "finger")):
                sel = self.pg == g
                if sel.any():
                    out[name] = np.minimum(out[name], d[:, sel].min(axis=1))
            if att is not None and (self.attached is None or self.attached.oid != oid):
                da = obj.signed_clearance(att.reshape(-1, 3)).reshape(N, -1)
                out["payload"] = np.minimum(out["payload"], da.min(axis=1))
        return out


def densify(path, max_step=0.03, return_index=False):
    path = np.asarray(path, float)
    out = [path[0]]
    idx = [0]
    for a, b in zip(path[:-1], path[1:]):
        n = int(np.ceil(np.abs(b - a).max() / max_step))
        for k in range(1, max(n, 1) + 1):
            out.append(a + (b - a) * k / max(n, 1))
        idx.append(len(out) - 1)
    if return_index:
        return np.array(out), idx
    return np.array(out)


class Planner:
    def __init__(self, checker, rng=None, log=None):
        self.ck = checker
        self.rm = checker.rm
        self.rng = rng or np.random.default_rng(0)
        self.log = log or (lambda *a, **k: None)
        lim = self.rm.limits[:7]
        self.lo = lim[:, 0] + 0.03
        self.hi = lim[:, 1] - 0.03
        self.relax = None
        self.goal_relax = None

    def path_ok(self, path, margins, exclude=(), finger=0.04, max_step=0.03):
        d = densify(path, max_step)
        return self._check_dense(d, margins, exclude, finger)

    def _check_dense(self, d, margins, exclude, finger):
        good, c = self.ck.ok(d, margins, exclude, finger)
        if self.relax is not None and not good.all():
            # configs near the start config may keep the (lower) clearance they already have
            q_ref, c_ref = self.relax
            near = np.abs(d - q_ref).max(axis=1) < 0.12
            if near.any():
                ok2 = np.ones(len(d), bool)
                for k, v in c.items():
                    need = min(margins.get(k, margins.get("default", 0.02)), c_ref.get(k, 1.0) - 0.004)
                    ok2 &= v >= need
                good = good | (near & ok2)
        if self.goal_relax is not None and not good.all():
            # the last few centimetres into a near-contact goal use near-contact margins
            q_goals, m_near = self.goal_relax
            near = np.zeros(len(d), bool)
            for qg in q_goals:
                near |= np.abs(d - qg).max(axis=1) < 0.15
            if near.any():
                ok3 = np.ones(len(d), bool)
                for k, v in c.items():
                    ok3 &= v >= m_near.get(k, 0.004)
                good = good | (near & ok3)
        return bool(good.all()), c, d

    def set_relax(self, q0, margins=None, exclude=(), finger=0.04):
        """Allow motions that start inside a low-clearance region to leave it."""
        if q0 is None:
            self.relax = None
            return
        c = self.ck.clearance(np.asarray(q0, float)[None, :7], exclude, finger)
        self.relax = (np.asarray(q0, float)[:7], {k: float(v[0]) for k, v in c.items()})

    def edge_ok(self, a, b, margins, exclude, finger):
        return self.path_ok([a, b], margins, exclude, finger)[0]

    def rrt_connect(self, q0, goals, margins, exclude=(), finger=0.04, max_iter=2500, step=0.25,
                    time_budget=6.0):
        t0 = time.time()
        Ta = [np.asarray(q0, float)]
        Pa = [-1]
        Tb = [np.asarray(g, float) for g in goals]
        Pb = [-1] * len(Tb)
        trees = [(Ta, Pa), (Tb, Pb)]
        start_side = 0

        def nearest(T, q):
            A = np.array(T)
            return int(np.argmin(np.abs(A - q).max(axis=1)))

        def extend(T, P, q, max_steps=1):
            i = nearest(T, q)
            a = T[i]
            d = q - a
            n = np.abs(d).max()
            new = a + d * min(1.0, step / max(n, 1e-9))
            if self.path_ok([new], margins, exclude, finger)[0] and self.edge_ok(a, new, margins, exclude, finger):
                T.append(new)
                P.append(i)
                return len(T) - 1, np.abs(new - q).max() < 1e-6
            return None, False

        def connect(T, P, q):
            last = None
            while True:
                idx, reached = extend(T, P, q)
                if idx is None:
                    return last, False
                last = idx
                if reached:
                    return last, True

        for it in range(max_iter):
            if time.time() - t0 > time_budget:
                break
            qr = self.rng.uniform(self.lo, self.hi) if self.rng.random() > 0.1 else np.array(trees[1][0][0])
            (TA, PA), (TB, PB) = trees
            ia, _ = extend(TA, PA, qr)
            if ia is not None:
                ib, ok = connect(TB, PB, TA[ia])
                if ok:
                    def trace(T, P, i):
                        out = []
                        while i != -1:
                            out.append(T[i])
                            i = P[i]
                        return out
                    pa = trace(TA, PA, ia)[::-1]
                    pb = trace(TB, PB, ib)
                    path = pa + pb[1:] if np.allclose(pa[-1], pb[0]) else pa + pb
                    if start_side == 1:
                        path = path[::-1]
                    self.log("rrt", iters=it, nodes=len(Ta) + len(Tb), seconds=round(time.time() - t0, 2))
                    return np.array(path)
            trees = trees[::-1]
            start_side = 1 - start_side
        self.log("rrt_fail", iters=it, seconds=round(time.time() - t0, 2))
        return None

    def _shortcut_step(self, path, margins, exclude, finger, rejected=None):
        i, j = sorted(self.rng.choice(len(path), 2, replace=False))
        if j - i < 2 or (rejected is not None and (i, j) in rejected):
            return path
        if self.edge_ok(path[i], path[j], margins, exclude, finger):
            if rejected is not None:
                rejected.clear()  # The retained waypoints have new indices.
            return path[:i + 1] + path[j:]
        if rejected is not None:
            rejected.add((i, j))
        return path

    def shortcut(self, path, margins, exclude=(), finger=0.04, iters=40):
        path = [np.asarray(p) for p in path]
        for _ in range(iters):
            if len(path) < 3:
                break
            path = self._shortcut_step(path, margins, exclude, finger)
        return np.array(path)

    def plan(self, q0, goals, margins, exclude=(), finger=0.04, lift_z=None, time_budget=6.0, allow_rrt=True):
        """Joint path from q0 to the first reachable goal (list of configs)."""
        q0 = np.asarray(q0, float)[:7]
        goals = [np.asarray(g, float)[:7] for g in goals]
        if not goals:
            return None, "no_goal"
        goals.sort(key=lambda g: np.abs(g - q0).max())
        for g in goals[:6]:
            ok, c, _ = self.path_ok([q0, g], margins, exclude, finger)
            if ok:
                return np.array([q0, g]), "direct"
        if lift_z is not None:
            for lz in (lift_z if isinstance(lift_z, (list, tuple)) else [lift_z]):
                for g in goals[:4]:
                    via = self.lift_route(q0, g, lz, margins, exclude, finger)
                    if via is not None:
                        return via, "lift"
        if not allow_rrt:
            return None, "no_simple_route"
        path = self.rrt_connect(q0, goals[:8], margins, exclude, finger, time_budget=time_budget)
        if path is None:
            return None, "rrt_fail"
        path = self.shortcut(path, margins, exclude, finger)
        return path, "rrt"

    def _lift_ik(self, R, p, q, finger, deadline):
        options = {} if deadline is None else {"deadline": deadline}
        return self.rm.solve_ik(R, p, q, n_random=8, finger=finger, **options)

    def lift_route(self, q0, g, lift_z, margins, exclude, finger, *, deadline=None):
        """Up-over-down route: raise EEF to lift_z, move above the goal, descend."""
        R0, p0 = self.rm.site_pose(self.rm.full_q(q0[None], finger))
        Rg, pg = self.rm.site_pose(self.rm.full_q(g[None], finger))
        R0, p0, Rg, pg = R0[0], p0[0], Rg[0], pg[0]
        za = max(lift_z, p0[2])
        zb = max(lift_z, pg[2])
        a = self._lift_ik(R0, np.array([p0[0], p0[1], za]), q0, finger, deadline)
        if len(a) == 0 or (deadline is not None and time.perf_counter() >= deadline):
            return None
        b = self._lift_ik(Rg, np.array([pg[0], pg[1], zb]), g, finger, deadline)
        if len(b) == 0:
            return None
        path = [q0, a[0], b[0], g]
        ok, _, _ = self.path_ok(path, margins, exclude, finger)
        return np.array(path) if ok else None


def path_distance(p, P):
    """Distance from the point p to the polyline P (n,3), n >= 1."""
    if len(P) == 1:
        return float(np.linalg.norm(p - P[0]))
    a, s = P[:-1], np.diff(P, axis=0)
    w = np.clip(((p - a) * s).sum(1) / np.maximum((s * s).sum(1), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(a + w[:, None] * s - p, axis=1).min())


@dataclass(frozen=True)
class JointTimed:
    """Time-parameterized joint trajectory sampled uniformly at dt."""
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    s: np.ndarray
    speed: np.ndarray
    accel: np.ndarray
    vel_scale: float = 1.0
    accel_scale: float = 1.0
    smooth_ramp: bool = False


def compute_inertial_dynamic_scale(
    load_state: InertialLoadState | None,
    held_attached: bool,
    grip_gap_m: float,
    thin_attached: bool = False,
) -> tuple[float, float]:
    """Compute (vel_scale, accel_scale) for carried-payload trajectory timing."""
    if not held_attached and not thin_attached:
        return 1.0, 1.0

    gap_m = float(grip_gap_m)
    thin = bool(thin_attached)
    if (
        load_state is not None
        and load_state.attached
        and abs(float(load_state.accel_scale) - 1.0) > 1e-9
    ):
        base_accel = float(load_state.accel_scale)
        extra_wide_or_thin = (gap_m > 0.065 or thin) and not (
            float(load_state.grip_gap_m) > 0.065 or bool(load_state.thin_hold)
        )
        if extra_wide_or_thin:
            base_accel -= 0.20
        accel_scale = float(np.clip(base_accel, 0.35, 1.0))
    else:
        active_load = load_state is not None and load_state.attached
        weight_n = max(0.0, float(load_state.estimated_weight_n)) if active_load else 0.0
        eff_gap = max(gap_m, float(load_state.grip_gap_m) if active_load else 0.0)
        eff_thin = thin or (bool(load_state.thin_hold) if active_load else False)
        penalty = 0.20 if (eff_gap > 0.065 or eff_thin) else 0.0
        accel_scale = float(np.clip(1.0 - 0.45 * (weight_n / 10.0) - penalty, 0.35, 1.0))

    vel_scale = float(max(0.55, math.sqrt(accel_scale)))
    return vel_scale, accel_scale


compute_inertial_Dynamic_scale = compute_inertial_dynamic_scale


def _s_ramp_weights(u_mid: np.ndarray, total_len: float) -> np.ndarray:
    """Smooth Hermite acceleration taper across the first/last 15% of arc length."""
    if total_len <= 1e-12:
        return np.ones_like(u_mid, dtype=float)
    s_norm = np.clip(u_mid / total_len, 0.0, 1.0)
    xi = np.clip(np.minimum(s_norm, 1.0 - s_norm) / S_RAMP_FRACTION, 0.0, 1.0)
    smooth = xi * xi * (3.0 - 2.0 * xi)
    return S_RAMP_FLOOR + (1.0 - S_RAMP_FLOOR) * smooth


def _retime_trace_timed(
    timed: Timed,
    dt: float,
    qd_max,
    *,
    vel_scale: float,
    accel_scale: float,
    use_ramp: bool,
    margins: dict | None,
    limits: dict | None,
) -> Timed:
    """Re-parameterize a certified SE(3)+arm Timed path with inertial limits and S-ramp tapering."""
    if (
        abs(vel_scale - 1.0) <= 1e-12
        and abs(accel_scale - 1.0) <= 1e-12
        and not use_ramp
        and qd_max is None
        and limits is None
    ):
        return timed

    P_in = np.asarray(timed.p, dtype=float)
    R_in = np.asarray(timed.R, dtype=float)
    Q_in = np.asarray(timed.q, dtype=float)
    V_in = np.asarray(timed.speed, dtype=float)
    K = len(P_in)
    if K <= 1:
        return timed

    m = margins or {}
    lim = limits or {}
    dt_val = float(lim.get("dt", timed.t[1] - timed.t[0] if len(timed.t) > 1 else dt))
    tube0 = float(m.get("tube0", 0.004))
    tube_k = float(m.get("tube_k", 0.022))
    tube_w = float(m.get("tube_w", 0.0))
    v_min = float(m.get("v_min", 0.05))
    w_min = float(m.get("w_min", 0.15))

    base_v_max = float(lim.get("v_max", max(float(V_in.max()), v_min)))
    base_a_max = float(lim.get("a_max", 0.25))
    base_w_max = float(lim.get("w_max", 1.2))
    raw_qd = qd_max if qd_max is not None else lim.get("qd_max")

    v_max_eff = max(v_min, base_v_max * vel_scale)
    a_max_eff = max(1e-4, base_a_max * accel_scale)
    w_max_eff = max(w_min, base_w_max * vel_scale)
    qd_eff = None if raw_qd is None else np.asarray(raw_qd, dtype=float) * vel_scale

    rot_in = Rotation.from_matrix(R_in)
    rel_in = (rot_in[:-1].inv() * rot_in[1:]).as_rotvec()
    dth_in = np.linalg.norm(rel_in, axis=1)
    du_in = np.linalg.norm(np.diff(P_in, axis=0), axis=1)
    dq_in = np.abs(np.diff(Q_in, axis=0)).max(axis=1)
    active = (du_in + dth_in + dq_in) > 1e-12
    if not np.any(active):
        return timed

    keep_idx = [0] + [int(i + 1) for i in np.flatnonzero(active)]
    Pk = P_in[keep_idx]
    Rk = R_in[keep_idx]
    Qk = Q_in[keep_idx]
    Vk = V_in[keep_idx]
    Vk[0] = 0.0
    Vk[-1] = 0.0

    rot_k = Rotation.from_matrix(Rk)
    rel_k = (rot_k[:-1].inv() * rot_k[1:]).as_rotvec()
    dth_k = np.linalg.norm(rel_k, axis=1)
    du_k = np.linalg.norm(np.diff(Pk, axis=0), axis=1)
    dq_k = np.linalg.norm(np.diff(Qk, axis=0), axis=1)
    ds_gen_k = np.sqrt(du_k ** 2 + (0.10 * dth_k) ** 2 + (0.05 * dq_k) ** 2)
    total_gen = float(ds_gen_k.sum())
    if total_gen <= 1e-12:
        return timed

    target_dense = max(128, len(Pk) * 2)
    sub_counts = np.maximum(1, np.ceil(ds_gen_k / total_gen * target_dense).astype(int))
    p_list, r_list, q_list, v_cap_list = [Pk[0]], [Rk[0]], [Qk[0]], [np.inf]
    for i in range(len(du_k)):
        nsub = int(sub_counts[i])
        fracs = np.arange(1, nsub + 1, dtype=float) / nsub
        p_seg = (1.0 - fracs)[:, None] * Pk[i] + fracs[:, None] * Pk[i + 1]
        r_seg = (rot_k[i] * Rotation.from_rotvec(fracs[:, None] * rel_k[i])).as_matrix()
        q_seg = (1.0 - fracs)[:, None] * Qk[i] + fracs[:, None] * Qk[i + 1]
        # v^2 is linear in arc-length fraction under constant segment acceleration.
        if i == 0 and len(du_k) == 1:
            v_seg = np.full(nsub, v_max_eff)
        else:
            v0_sq = (v_max_eff ** 2) if i == 0 and Vk[i] == 0.0 and Vk[i + 1] == 0.0 else Vk[i] ** 2
            v_seg = np.sqrt(np.maximum(0.0, (1.0 - fracs) * v0_sq + fracs * (Vk[i + 1] ** 2)))
            # Do not let original start/end constant-accel ramps artificially exceed or choke when uncertified:
            # v_orig(f) already equals sqrt(2 * a_orig * u) >= sqrt(2 * a_eff * u) whenever a_eff <= a_orig.
        p_list.extend(p_seg)
        r_list.extend(r_seg)
        q_list.extend(q_seg)
        v_cap_list.extend(v_seg)

    p = np.asarray(p_list, dtype=float)
    R = np.asarray(r_list, dtype=float)
    q = np.asarray(q_list, dtype=float)
    v_orig_cap = np.asarray(v_cap_list, dtype=float)

    rot = Rotation.from_matrix(R)
    rel = (rot[:-1].inv() * rot[1:]).as_rotvec()
    dth = np.linalg.norm(rel, axis=1)
    du = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total_pos = float(du.sum())

    if total_pos > 1e-9:
        u_cum = np.r_[0.0, np.cumsum(du)]
        u_mid = 0.5 * (u_cum[:-1] + u_cum[1:])
        w_ramp = _s_ramp_weights(u_mid, total_pos) if use_ramp else np.ones_like(du)
        a_seg = a_max_eff * w_ramp

        v_cap_floor = np.maximum(v_orig_cap, v_min)
        vc = np.minimum(v_cap_floor, v_max_eff)
        vc[[0, -1]] = 0.0
        seg = np.minimum.reduce([
            np.maximum(np.minimum(vc[:-1], vc[1:]), 0.0),
            np.full_like(du, v_max_eff),
            np.divide(w_max_eff * du, dth, out=np.full_like(du, np.inf), where=dth > 0),
        ])
        # Keep interior speed caps bounded by v_cap_floor while allowing endpoints to ramp from 0.
        seg[0] = min(v_max_eff, float(v_cap_floor[1]), float(w_max_eff * du[0] / dth[0]) if dth[0] > 0 else np.inf)
        seg[-1] = min(v_max_eff, float(v_cap_floor[-2]), float(w_max_eff * du[-1] / dth[-1]) if dth[-1] > 0 else np.inf)

        need = None
        if qd_eff is not None:
            need = (np.abs(np.diff(q[:, :len(qd_eff)], axis=0)) / qd_eff).max(axis=1)
            seg = np.minimum(seg, np.divide(du, need, out=np.full_like(du, np.inf), where=need > 0))

        cap = np.minimum(np.r_[seg[0], seg], np.r_[seg, seg[-1]])
        cap[[0, -1]] = 0.0

        U = np.r_[0.0, np.cumsum(2.0 * a_seg * du)]
        w = U + np.minimum.accumulate(cap ** 2 - U)
        w = np.minimum.accumulate((w + U)[::-1])[::-1] - U
        v = np.sqrt(np.maximum(w, 0.0))

        vs = v[:-1] + v[1:]
        w_rate = w_max_eff * (w_ramp if use_ramp else 1.0)
        seg_t = np.maximum(
            np.divide(2.0 * du, vs, out=np.zeros_like(du), where=vs > 0),
            dth / np.maximum(w_rate, 1e-6),
        )
        if need is not None:
            seg_t = np.maximum(seg_t, need / (w_ramp if use_ramp else 1.0))
    else:
        # Pure in-place rotation or posture change (du == 0 everywhere).
        need = (
            (np.abs(np.diff(q[:, :len(qd_eff)], axis=0)) / qd_eff).max(axis=1)
            if qd_eff is not None
            else np.zeros_like(dth)
        )
        ds_rot = np.maximum(dth / max(w_max_eff, 1e-6), need)
        total_rot = float(ds_rot.sum())
        if total_rot <= 1e-12:
            return timed
        u_cum = np.r_[0.0, np.cumsum(ds_rot)]
        u_mid = 0.5 * (u_cum[:-1] + u_cum[1:])
        w_ramp = _s_ramp_weights(u_mid, total_rot) if use_ramp else np.ones_like(ds_rot)
        a_rot = (2.0 * accel_scale) * w_ramp
        cap = np.ones(len(ds_rot) + 1, dtype=float)
        cap[[0, -1]] = 0.0
        U = np.r_[0.0, np.cumsum(2.0 * a_rot * ds_rot)]
        w = U + np.minimum.accumulate(cap ** 2 - U)
        w = np.minimum.accumulate((w + U)[::-1])[::-1] - U
        rate_s = np.sqrt(np.maximum(w, 0.0))
        rs = rate_s[:-1] + rate_s[1:]
        seg_t = np.divide(2.0 * ds_rot, rs, out=ds_rot.copy(), where=rs > 0)
        v = np.zeros(len(ds_rot) + 1, dtype=float)
        vs = np.zeros_like(ds_rot)

    tk = np.r_[0.0, np.cumsum(seg_t)]
    n_steps = max(1, int(np.ceil(tk[-1] / dt_val - 1e-9)))
    t_out = np.arange(n_steps + 1) * dt_val

    k = np.clip(np.searchsorted(tk, t_out, side="right") - 1, 0, len(du) - 1)
    x = np.clip((t_out - tk[k]) / np.maximum(seg_t[k], 1e-12), 0.0, 1.0)
    v0, v1 = v[k], v[k + 1]
    f = np.where(vs[k] > 0, x * (2.0 * v0 + (v1 - v0) * x) / np.where(vs[k] > 0, vs[k], 1.0), x)
    speed = v0 + (v1 - v0) * x
    rate = np.divide(dth, du, out=np.zeros_like(du), where=du > 0)
    omega = np.where(
        du[k] > 0,
        rate[k] * speed,
        np.divide(dth[k], seg_t[k], out=np.zeros_like(x), where=seg_t[k] > 0),
    )
    omega = np.where(t_out >= tk[-1] - 1e-12, 0.0, omega)
    tube = np.minimum(tube0 + tube_k * speed + tube_w * omega, float(np.max(timed.tube)))
    tube = np.maximum(tube, float(np.min(timed.tube)))

    p_out = (1.0 - f)[:, None] * p[k] + f[:, None] * p[k + 1]
    R_out = (rot[k] * Rotation.from_rotvec(f[:, None] * rel[k])).as_matrix()
    q_out = (1.0 - f)[:, None] * q[k] + f[:, None] * q[k + 1]
    p_out[0], R_out[0], q_out[0] = P_in[0], R_in[0], Q_in[0]
    p_out[-1], R_out[-1], q_out[-1] = P_in[-1], R_in[-1], Q_in[-1]
    speed[0] = 0.0
    speed[-1] = 0.0
    return Timed(t=t_out, p=p_out, R=R_out, q=q_out, tube=tube, speed=speed)


def time_parameterize(
    path,
    dt: float = 0.05,
    qd_max=None,
    qdd_max=None,
    *,
    vel_scale: float = 1.0,
    accel_scale: float = 1.0,
    smooth_ramp: bool = False,
    margins: dict | None = None,
    limits: dict | None = None,
):
    """Time-parameterize a Timed SE(3) trajectory or joint-space polyline with load-adaptive scaling.

    Applies smooth Hermite S-ramp acceleration tapering on the first and last 15% of arc length
    whenever ``accel_scale < 0.95`` or ``smooth_ramp=True``.
    """
    v_scale = float(vel_scale)
    a_scale = float(accel_scale)
    if v_scale <= 0.0 or a_scale <= 0.0 or dt <= 0.0:
        raise ValueError("dt, vel_scale, and accel_scale must be positive")
    use_ramp = bool(smooth_ramp or a_scale < 0.95)

    if isinstance(path, Timed):
        return _retime_trace_timed(
            path,
            dt,
            qd_max,
            vel_scale=v_scale,
            accel_scale=a_scale,
            use_ramp=use_ramp,
            margins=margins,
            limits=limits,
        )

    Q_raw = np.atleast_2d(np.asarray(path, dtype=float))
    dof = Q_raw.shape[1]
    if len(Q_raw) <= 1:
        q0 = Q_raw[:1].copy() if len(Q_raw) == 1 else np.zeros((1, dof))
        return JointTimed(
            t=np.array([0.0]),
            q=q0,
            qd=np.zeros_like(q0),
            qdd=np.zeros_like(q0),
            s=np.array([0.0]),
            speed=np.array([0.0]),
            accel=np.array([0.0]),
            vel_scale=v_scale,
            accel_scale=a_scale,
            smooth_ramp=use_ramp,
        )

    if qd_max is None:
        qd_base = np.asarray(
            DEFAULT_JOINT_VEL_MAX if dof == 7 else np.full(dof, 2.175), dtype=float
        )
    else:
        qd_base = np.broadcast_to(np.asarray(qd_max, dtype=float), (dof,)).copy()
    if qdd_max is None:
        qdd_base = np.asarray(
            DEFAULT_JOINT_ACC_MAX if dof == 7 else np.full(dof, 3.0), dtype=float
        )
    else:
        qdd_base = np.broadcast_to(np.asarray(qdd_max, dtype=float), (dof,)).copy()

    qd_lim = np.maximum(1e-4, qd_base * v_scale)
    qdd_lim = np.maximum(1e-4, qdd_base * a_scale)

    seg_diffs = np.diff(Q_raw, axis=0)
    seg_lens = np.linalg.norm(seg_diffs, axis=1)
    keep = seg_lens > 1e-12
    if not np.any(keep):
        q0 = Q_raw[:1].copy()
        return JointTimed(
            t=np.array([0.0]),
            q=q0,
            qd=np.zeros_like(q0),
            qdd=np.zeros_like(q0),
            s=np.array([0.0]),
            speed=np.array([0.0]),
            accel=np.array([0.0]),
            vel_scale=v_scale,
            accel_scale=a_scale,
            smooth_ramp=use_ramp,
        )

    knots = [Q_raw[0]] + [Q_raw[i + 1] for i in np.flatnonzero(keep)]
    Q_knots = np.asarray(knots, dtype=float)
    knot_diffs = np.diff(Q_knots, axis=0)
    knot_lens = np.linalg.norm(knot_diffs, axis=1)
    total_len = float(knot_lens.sum())

    # Subdivide each knot segment finely so the 15% S-ramp regions are smoothly resolved.
    target_samples = max(128, int(np.ceil(total_len / 0.005)))
    sub_counts = np.maximum(1, np.ceil(knot_lens / total_len * target_samples).astype(int))
    dense_q = [Q_knots[0]]
    corner_indices = []
    for idx, nsub in enumerate(sub_counts):
        if idx > 0:
            corner_indices.append(len(dense_q) - 1)
        fracs = np.arange(1, int(nsub) + 1, dtype=float) / int(nsub)
        dense_q.extend((1.0 - fracs)[:, None] * Q_knots[idx] + fracs[:, None] * Q_knots[idx + 1])
    Q = np.asarray(dense_q, dtype=float)

    dq = np.diff(Q, axis=0)
    ds = np.linalg.norm(dq, axis=1)
    abs_tau = np.abs(dq) / np.maximum(ds[:, None], 1e-12)

    v_seg = 1.0 / np.maximum((abs_tau / qd_lim[None, :]).max(axis=1), 1e-12)
    a_base = 1.0 / np.maximum((abs_tau / qdd_lim[None, :]).max(axis=1), 1e-12)

    u_cum = np.r_[0.0, np.cumsum(ds)]
    u_mid = 0.5 * (u_cum[:-1] + u_cum[1:])
    w_ramp = _s_ramp_weights(u_mid, u_cum[-1]) if use_ramp else np.ones_like(ds)
    a_seg = a_base * w_ramp

    cap = np.minimum(np.r_[v_seg[0], v_seg], np.r_[v_seg, v_seg[-1]])
    cap[[0, -1]] = 0.0
    for c_idx in corner_indices:
        t_prev = dq[c_idx - 1] / max(ds[c_idx - 1], 1e-12)
        t_next = dq[c_idx] / max(ds[c_idx], 1e-12)
        cos_turn = float(np.clip(np.dot(t_prev, t_next), -1.0, 1.0))
        if cos_turn < 0.999:
            # Bound instantaneous velocity jump across sharp polyline corners.
            delta_tau = np.abs(t_next - t_prev)
            corner_cap = float(np.min(qdd_lim * dt / np.maximum(delta_tau, 1e-9)))
            cap[c_idx] = min(cap[c_idx], corner_cap)

    U = np.r_[0.0, np.cumsum(2.0 * a_seg * ds)]
    w = U + np.minimum.accumulate(cap ** 2 - U)
    w = np.minimum.accumulate((w + U)[::-1])[::-1] - U
    v = np.sqrt(np.maximum(w, 0.0))

    vs = v[:-1] + v[1:]
    seg_t = np.divide(2.0 * ds, vs, out=np.zeros_like(ds), where=vs > 0)
    seg_a = np.divide(v[1:] ** 2 - v[:-1] ** 2, 2.0 * ds, out=np.zeros_like(ds), where=ds > 0)
    tk = np.r_[0.0, np.cumsum(seg_t)]
    n_steps = max(1, int(np.ceil(tk[-1] / dt - 1e-9)))
    t_out = np.arange(n_steps + 1) * float(dt)

    k = np.clip(np.searchsorted(tk, t_out, side="right") - 1, 0, len(ds) - 1)
    x = np.clip((t_out - tk[k]) / np.maximum(seg_t[k], 1e-12), 0.0, 1.0)
    v0, v1 = v[k], v[k + 1]
    f = np.where(vs[k] > 0, x * (2.0 * v0 + (v1 - v0) * x) / np.where(vs[k] > 0, vs[k], 1.0), x)

    active_mask = t_out < tk[-1] - 1e-12
    speed = np.where(active_mask, v0 + (v1 - v0) * x, 0.0)
    speed[0] = 0.0
    speed[-1] = 0.0
    accel = np.where(active_mask, seg_a[k], 0.0)

    q_out = (1.0 - f)[:, None] * Q[k] + f[:, None] * Q[k + 1]
    q_out[0] = Q_raw[0]
    q_out[-1] = Q_raw[-1]
    s_out = u_cum[k] + f * ds[k]
    s_out[0] = 0.0
    s_out[-1] = u_cum[-1]

    tau_k = dq[k] / np.maximum(ds[k][:, None], 1e-12)
    qd_out = tau_k * speed[:, None]
    qdd_out = tau_k * accel[:, None]

    return JointTimed(
        t=t_out,
        q=q_out,
        qd=qd_out,
        qdd=qdd_out,
        s=s_out,
        speed=speed,
        accel=accel,
        vel_scale=v_scale,
        accel_scale=a_scale,
        smooth_ramp=use_ramp,
    )
