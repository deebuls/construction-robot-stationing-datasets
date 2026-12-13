"""Stationing evaluation: rigid vs rigid+tilt vs surrogate vs surrogate+tilt.

  python run_surrogate_acc_eval.py --lodo --feature-set q_tilt      # train per target, evaluate on it
  python run_surrogate_acc_eval.py --ckpt surrogate_acc_ckpt.pt     # evaluate a fixed checkpoint

Changes vs. the first version:
  * position factor is a custom pose-only factor (no frozen-prior hack on the prism offset)
  * T_world_base initialised with Kabsch (as in the paper) and solved with Levenberg-Marquardt
  * labels/inference share the calibrated prism offset (see surrogate_common.py)
  * leave-one-dataset-out mode and a per-dataset table
  * accelerometer sign / frame check against the flat dataset
"""
import argparse
import os
import tempfile
from functools import partial

import gtsam
import kinpy as kp
import numpy as np

from include.measurement import StationingShape, read_dataset_from_yaml
from surrogate_acc_bridge import load_surrogate, predict_surrogate_acc
from surrogate_common import (WORLD_UP, calibrate_prism_offset, fit_rigid, get_acc_base, prism_in_base,
                              skew)
from train_surrogate import train_surrogate

ALL_TARGETS = ["pallet", "orthogonal_wood", "wood_left_track", "seesaw", "diagonal_wood", "outdoor"]
MODES = {"rigid": (False, False), "rigid+tilt": (False, True),
         "surr": (True, False), "surr+tilt": (True, True)}


# ----------------------------------------------------------------------------- factors
def position_factor(p_base, meas, this, values, J):
    """r = T_world_base * p_base - meas.  Right perturbation T*Exp(xi), xi=(omega, rho)."""
    T = values.atPose3(this.keys()[0])
    R = T.rotation().matrix()
    if J is not None:
        J[0] = np.hstack([-R @ skew(p_base), R])
    return R @ p_base + np.asarray(T.translation(), float).ravel() - meas


def gravity_tilt_factor(u_base, this, values, J):
    """R_world_base * u_base should equal world up (rank 2; yaw is unobservable)."""
    R = values.atPose3(this.keys()[0]).rotation().matrix()
    if J is not None:
        H = np.zeros((3, 6))
        H[:, 0:3] = -R @ skew(u_base)
        J[0] = H
    return R @ u_base - WORLD_UP


# ----------------------------------------------------------------------------- solve / eval
def prism_points(robot, ms, t_ee_prism, bundle, sigma_floor):
    pts, sig = [], []
    for m in ms:
        p = prism_in_base(robot, m, t_ee_prism)
        if bundle is None:
            s = np.full(3, sigma_floor)
        else:
            dp, s_pred = predict_surrogate_acc(bundle, m)
            p, s = p + dp, np.sqrt(s_pred ** 2 + sigma_floor ** 2)   # floor stops over-confidence
        pts.append(p); sig.append(s)
    return np.array(pts), np.array(sig)


def mean_up_vector(ms, acc_sign, R_off=None):
    """Mean measured 'up' direction (base frame), optionally corrected by the calibrated offset."""
    us = [get_acc_base(m) for m in ms]
    us = [u / np.linalg.norm(u) for u in us if np.linalg.norm(u) > 1e-6]
    if not us:
        return None
    u = acc_sign * np.mean(us, axis=0)
    u = u / np.linalg.norm(u)
    return u if R_off is None else R_off @ u


def rotation_between(a, b):
    """Minimal rotation matrix taking unit vector a to unit vector b (Rodrigues)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.eye(3)
    K = skew(v / n)
    th = np.arctan2(n, c)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def estimate_acc_offset(robot, calib_meas, t_ee_prism, acc_sign):
    """Constant accelerometer offset (bias + mounting) from the calibration dataset.

    On `flat` the base pose is fixed, so one rigid fit gives R_world_base; the expected 'up' in the
    base frame is R^T @ up. Returns R_off with R_off @ u_meas ~= expected (same idea as the paper's
    VJM&BT, which only trusts *relative* tilt, and as its bias state)."""
    pts = np.array([prism_in_base(robot, m, t_ee_prism) for m in calib_meas])
    ts = np.array([np.asarray(m.t_plt_prism, float) for m in calib_meas])
    R, _ = fit_rigid(pts, ts)
    u_exp = R.T @ WORLD_UP
    u_meas = mean_up_vector(calib_meas, acc_sign)
    R_off = rotation_between(u_meas, u_exp)
    ang = np.degrees(np.arccos(np.clip(float(u_meas @ u_exp), -1, 1)))
    print(f"accelerometer offset on calibration data: {ang:.2f} deg (applied as a constant rotation)")
    return R_off


def solve_station(robot, station, t_ee_prism, bundle, use_tilt, cfg):
    ms = station.stationing_measurements
    pts, sig = prism_points(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    meas = np.array([np.asarray(m.t_plt_prism, float) for m in ms])

    R0, t0 = fit_rigid(pts, meas)                       # Kabsch init
    key = gtsam.symbol("T", 0)
    init = gtsam.Values()
    init.insert(key, gtsam.Pose3(gtsam.Rot3(R0), t0))

    g = gtsam.NonlinearFactorGraph()
    for p, z, s in zip(pts, meas, sig):
        g.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(s), [key], partial(position_factor, p, z)))
    if use_tilt:
        u = mean_up_vector(ms, cfg.acc_sign, getattr(cfg, 'acc_R_off', None))
        if u is not None:   # ONE factor per station, from the mean direction
            g.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas([cfg.tilt_sigma] * 3),
                                     [key], partial(gravity_tilt_factor, u)))
    return gtsam.LevenbergMarquardtOptimizer(g, init).optimize().atPose3(key)


def evaluate_station(robot, station, T, t_ee_prism, bundle, cfg):
    ms = station.evaluation_measurements
    pts, _ = prism_points(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    R, t = T.rotation().matrix(), np.asarray(T.translation(), float).ravel()
    est = pts @ R.T + t
    return np.array([np.asarray(m.t_plt_prism, float) for m in ms]) - est


def r95(res):
    return (1e3 * np.percentile(np.linalg.norm(res[:, :2], axis=1), 95),
            1e3 * np.percentile(np.abs(res[:, 2]), 95))


def usable(st, min_stat=3):
    """A station needs >=3 stationing points to fit a pose and >=1 evaluation point to score."""
    return len(st.stationing_measurements) >= min_stat and len(st.evaluation_measurements) >= 1


def evaluate_dataset(robot, stations, t_ee_prism, bundle, cfg):
    n_all = len(stations)
    stations = [st for st in stations if usable(st)]
    print(f"  {len(stations)}/{n_all} usable stations "
          f"(stationing pts: {sorted({len(s.stationing_measurements) for s in stations})}, "
          f"eval pts: {sorted({len(s.evaluation_measurements) for s in stations})[:5]}...)")
    if not stations:
        raise RuntimeError("no usable stations -- check StationingShape (--shape) for this dataset")
    out = {}
    for mode, (use_s, use_t) in MODES.items():
        b = bundle if use_s else None
        res = []
        for st in stations:
            T = solve_station(robot, st, t_ee_prism, b, use_t, cfg)
            res.append(evaluate_station(robot, st, T, t_ee_prism, b, cfg))
        out[mode] = np.concatenate(res)
    return out


def check_acc_convention(robot, stations, t_ee_prism, cfg, n=10):
    """Angle between R_world_base @ (sign*u) and world up on the flat dataset. Should be ~ a few deg."""
    stations = [st for st in stations if usable(st)][:n]
    if not stations:
        print("  no usable stations for the accelerometer check"); return
    for sign in (+1.0, -1.0):
        angs = []
        for st in stations:
            T = solve_station(robot, st, t_ee_prism, None, False, cfg)
            u = mean_up_vector(st.stationing_measurements, sign)
            if u is not None:
                c = np.clip(float((T.rotation().matrix() @ u) @ WORLD_UP), -1, 1)
                angs.append(np.degrees(np.arccos(c)))
        print(f"  acc_sign={sign:+.0f}: mean angle to world-up = {np.mean(angs):6.2f} deg")
    print("  -> pick the sign with the small angle. If both are large, the accelerometer frame "
          "differs from the base frame (use the URDF tilt_sensor_* transform).")


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--urdf", default="data/trailblazer.urdf")
    ap.add_argument("--shape", default="CROSS", help="paper uses the 4-point square; check StationingShape")
    ap.add_argument("--calibration", default="flat")
    ap.add_argument("--targets", nargs="*", default=ALL_TARGETS)
    ap.add_argument("--ckpt", default="surrogate_acc_ckpt.pt")
    ap.add_argument("--lodo", action="store_true")
    ap.add_argument("--npz", default="surrogate_train_data.npz")
    ap.add_argument("--feature-set", default="q_tilt")
    ap.add_argument("--ensemble", type=int, default=3)
    ap.add_argument("--tilt-sigma", type=float, default=0.005)   # rad; 0.02 is too loose to matter
    ap.add_argument("--acc-sign", type=float, default=1.0)
    ap.add_argument("--sigma-floor", type=float, default=0.001)  # m
    ap.add_argument("--check-acc", action="store_true")
    ap.add_argument("--acc-offset", action="store_true",
                    help="calibrate a constant accelerometer offset on the calibration dataset")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--check-dataset", default="pallet", help="dataset used by --check-acc (not flat)")
    cfg = ap.parse_args()

    shape = getattr(StationingShape, cfg.shape)
    robot = kp.build_chain_from_urdf(open(cfg.urdf).read())
    _, calib_meas = read_dataset_from_yaml(f"{cfg.data_dir}/{cfg.calibration}.yaml", shape)
    t_ee_prism = calibrate_prism_offset(robot, calib_meas)
    print(f"t_ee_prism = {t_ee_prism}")
    cfg.acc_R_off = (estimate_acc_offset(robot, calib_meas, t_ee_prism, cfg.acc_sign)
                     if cfg.acc_offset else np.eye(3))
    if cfg.check_acc:
        chk, _ = read_dataset_from_yaml(f"{cfg.data_dir}/{cfg.check_dataset}.yaml", shape)
        print(f"accelerometer check on '{cfg.check_dataset}' ({len(chk)} stations)")
        check_acc_convention(robot, chk, t_ee_prism, cfg)

    fixed_bundle = None if cfg.lodo else load_surrogate(cfg.ckpt)
    table, pooled = {}, {m: [] for m in MODES}
    for tgt in cfg.targets:
        if cfg.lodo:
            ck = os.path.join(tempfile.gettempdir(), f"surrogate_lodo_{tgt}.pt")
            print(f"\n== LODO: training without '{tgt}' ({cfg.feature_set})")
            train_surrogate(cfg.npz, [tgt], cfg.feature_set, ck, n_ensemble=cfg.ensemble,
                            epochs=cfg.epochs)
            bundle = load_surrogate(ck)
        else:
            bundle = fixed_bundle
            if tgt not in bundle["holdout"]:
                print(f"[warn] '{tgt}' was in the training set of {cfg.ckpt} -> optimistic numbers")
        stations, _ = read_dataset_from_yaml(f"{cfg.data_dir}/{tgt}.yaml", shape)
        print(f"[{tgt}]")
        res = evaluate_dataset(robot, stations, t_ee_prism, bundle, cfg)
        table[tgt] = {m: r95(r) for m, r in res.items()}
        for m, r in res.items():
            pooled[m].append(r)

    print("\n95% error [mm]  (xy | z)")
    print(f"{'dataset':18s}" + "".join(f"{m:>16s}" for m in MODES))
    for tgt, row in table.items():
        print(f"{tgt:18s}" + "".join(f"{row[m][0]:8.1f} |{row[m][1]:5.1f}" for m in MODES))
    allrow = {m: r95(np.concatenate(v)) for m, v in pooled.items()}
    print(f"{'ALL':18s}" + "".join(f"{allrow[m][0]:8.1f} |{allrow[m][1]:5.1f}" for m in MODES))
    

