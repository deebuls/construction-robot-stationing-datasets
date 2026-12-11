"""Shared helpers for the surrogate pipeline.

Everything that must be identical between data collection, training and
inference (feature construction, prism offset, rigid fit) lives here so the
three stages cannot drift apart.
"""
from __future__ import annotations

from functools import partial

import numpy as np

EE_LINK = "dsr_link6"
COLUMN_JOINT = "column_prismatic_joint"
# Attribute-name fallbacks -- check include/measurement.py and trim to the real names.
ACC_BASE_NAMES = ("a_base", "acc_base", "base_acc")
ACC_COLUMN_NAMES = ("a_column", "acc_column", "column_acc", "a_tip")
WORLD_UP = np.array([0.0, 0.0, 1.0])

# q        : joint states only (pure learned kinematic calibration, no IMU)
# q_phys   : q + column segment overlaps l1, l2 and 1/l1, 1/l2 (deflection ~ 1/l in the paper)
# q_tilt   : q_phys + base roll/pitch + (column - base) relative roll/pitch
# q_rawacc : q + raw accelerometer vectors (the original design; prone to fingerprinting)
FEATURE_SETS = ("q", "q_phys", "q_tilt", "q_rawacc")


# ----------------------------------------------------------------------------- measurements
def _first_attr(m, names) -> np.ndarray:
    for n in names:
        v = getattr(m, n, None)
        if v is not None:
            return np.asarray(v, dtype=np.float64).ravel()
    raise AttributeError(f"measurement has none of the attributes {names}")


def get_acc_base(m) -> np.ndarray:
    return _first_attr(m, ACC_BASE_NAMES)


def get_acc_column(m) -> np.ndarray:
    return _first_attr(m, ACC_COLUMN_NAMES)


def joint_vector(m) -> np.ndarray:
    return np.asarray(m.joint_states, dtype=np.float64).ravel()


# ----------------------------------------------------------------------------- geometry
def skew(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fit_rigid(A: np.ndarray, B: np.ndarray):
    """Least-squares rigid fit (Kabsch). Returns R, t such that B ~= A @ R.T + t."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def fk_T_base_ee(robot, m) -> np.ndarray:
    cfg = {n: m.joint_states[i] for i, n in enumerate(m.joint_names)}
    return robot.forward_kinematics(cfg)[EE_LINK].matrix()


def prism_in_base(robot, m, t_ee_prism) -> np.ndarray:
    """Rigid-model prism position in the base frame, using the *calibrated* offset."""
    T = fk_T_base_ee(robot, m)
    return T[:3, :3] @ np.asarray(t_ee_prism, float).ravel() + T[:3, 3]


def calibrate_prism_offset(robot, calibration_measurements) -> np.ndarray:
    """Rigid-model hand-eye calibration of t_ee_prism (same as the repo's example)."""
    import gtsam
    from example_handeye import hand_eye_position_factor  # from the dataset repo

    graph = gtsam.NonlinearFactorGraph()
    T_key, P_key = gtsam.symbol("T", 0), gtsam.symbol("P", 0)

    fk = robot.forward_kinematics({})
    T_ee_prism = np.linalg.inv(fk[EE_LINK].matrix()) @ fk["prism"].matrix()
    t_init = gtsam.Point3(T_ee_prism[0:3, 3])

    init = gtsam.Values()
    init.insert(T_key, gtsam.Pose3())
    init.insert(P_key, t_init)
    graph.add(gtsam.PriorFactorPoint3(P_key, t_init, gtsam.noiseModel.Diagonal.Sigmas([0.05] * 3)))
    noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.001] * 3))
    for m in calibration_measurements:
        graph.add(gtsam.CustomFactor(
            noise, [T_key, P_key],
            partial(hand_eye_position_factor, m.t_plt_prism, gtsam.Pose3(fk_T_base_ee(robot, m)), 0, 1)))
    result = gtsam.GaussNewtonOptimizer(graph, init, gtsam.GaussNewtonParams()).optimize()
    return np.asarray(result.atPoint3(P_key), dtype=np.float64).ravel()


# ----------------------------------------------------------------------------- features
def _tilt(a) -> np.ndarray:
    """Roll/pitch of the measured gravity direction (sensor frame ~ base frame assumed)."""
    a = np.asarray(a, float).ravel()
    a = a / (np.linalg.norm(a) + 1e-12)
    return np.array([np.arctan2(a[1], a[2]), np.arctan2(-a[0], np.hypot(a[1], a[2]))])


def _overlaps(q: np.ndarray, joint_names) -> np.ndarray:
    """Segment overlaps from the dataset README (mimic-joint form) and their inverses."""
    names = list(joint_names)
    if COLUMN_JOINT not in names:
        return np.zeros(0)
    s = q[names.index(COLUMN_JOINT)]
    l1 = max(1.448 - (0.5 * s - 0.706), 1e-3)
    l2 = max(1.414 - (0.5 * s - 0.736), 1e-3)
    return np.array([l1, l2, 1.0 / l1, 1.0 / l2])


def build_features(q, a_base, a_col, joint_names, feature_set: str) -> np.ndarray:
    q = np.asarray(q, float).ravel()
    if feature_set == "q":
        f = [q]
    elif feature_set == "q_phys":
        f = [q, _overlaps(q, joint_names)]
    elif feature_set == "q_tilt":
        tb, tc = _tilt(a_base), _tilt(a_col)
        f = [q, _overlaps(q, joint_names), tb, tc - tb]
    elif feature_set == "q_rawacc":
        f = [q, np.asarray(a_base, float).ravel(), np.asarray(a_col, float).ravel()]
    else:
        raise ValueError(f"unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}")
    return np.concatenate(f).astype(np.float32)
