"""Stationing evaluation (`surr` mode only) with 4 surrogate losses and GTSAM distributions.

Trains and/or evaluates across the 4 loss functions from `train_robust_surrogate.py`:
  * gaussian-beta
  * student-t-fixed-mu
  * laplace
  * cauchy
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
from surrogate_common import calibrate_prism_offset, fit_rigid, prism_in_base, skew
from train_robust_surrogate import LOSS_CHOICES, normalize_loss_name, train_surrogate

ALL_TARGETS = ["pallet", "orthogonal_wood", "wood_left_track", "seesaw", "diagonal_wood", "outdoor"]
MODES = {"surr": (True, False)}


# ----------------------------------------------------------------------------- factors & distributions
def position_factor(p_base, meas, this, values, J):
    """r = T_world_base * p_base - meas. Right perturbation T*Exp(xi), xi=(omega, rho)."""
    T = values.atPose3(this.keys()[0])
    R = T.rotation().matrix()
    if J is not None:
        J[0] = np.hstack([-R @ skew(p_base), R])
    return R @ p_base + np.asarray(T.translation(), float).ravel() - meas


def build_distribution_noise_model(sigma: np.ndarray, dist_name: str, df: float = 3.0, k: float = 1.345):
    """Map one of the 4 distributions onto a GTSAM noise model for `position_factor`."""
    dist = normalize_loss_name(dist_name)
    base = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigma, dtype=float))

    if dist == "gaussian-beta":
        # Huber-damped Gaussian noise model for bounded outlier influence
        m_est = gtsam.noiseModel.mEstimator.Huber.Create(k)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "student-t-fixed-mu":
        # Heavy-tailed Student-t approximation via Cauchy m-estimator scaled by sqrt(df / (df + 2))
        t_scale = k * np.sqrt(max(df, 1.0) / (max(df, 1.0) + 2.0))
        m_est = gtsam.noiseModel.mEstimator.Cauchy.Create(t_scale)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "laplace":
        # L1-like heavy-tail damping via Huber m-estimator
        m_est = gtsam.noiseModel.mEstimator.Huber.Create(min(k, 1.345))
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "cauchy":
        # Strongly redescending Cauchy m-estimator for heavy-tailed outliers
        m_est = gtsam.noiseModel.mEstimator.Cauchy.Create(k)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    raise ValueError(f"Unsupported distribution '{dist_name}'")


# ----------------------------------------------------------------------------- solve / eval
def prism_points(robot, ms, t_ee_prism, bundle, sigma_floor):
    pts, sig = [], []
    for m in ms:
        p = prism_in_base(robot, m, t_ee_prism)
        dp, s_pred = predict_surrogate_acc(bundle, m)
        p, s = p + dp, np.sqrt(s_pred ** 2 + sigma_floor ** 2)
        pts.append(p)
        sig.append(s)
    return np.array(pts), np.array(sig)


def solve_station(robot, station, t_ee_prism, bundle, cfg, dist_name: str):
    ms = station.stationing_measurements
    pts, sig = prism_points(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    meas = np.array([np.asarray(m.t_plt_prism, float) for m in ms])

    R0, t0 = fit_rigid(pts, meas)
    key = gtsam.symbol("T", 0)
    init = gtsam.Values()
    init.insert(key, gtsam.Pose3(gtsam.Rot3(R0), t0))

    g = gtsam.NonlinearFactorGraph()
    for p, z, s in zip(pts, meas, sig):
        noise = build_distribution_noise_model(s, dist_name, df=cfg.df, k=cfg.loss_k)
        g.add(gtsam.CustomFactor(noise, [key], partial(position_factor, p, z)))
    return gtsam.LevenbergMarquardtOptimizer(g, init).optimize().atPose3(key)


def evaluate_station(robot, station, T, t_ee_prism, bundle, cfg):
    ms = station.evaluation_measurements
    pts, _ = prism_points(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    R, t = T.rotation().matrix(), np.asarray(T.translation(), float).ravel()
    est = pts @ R.T + t
    return np.array([np.asarray(m.t_plt_prism, float) for m in ms]) - est


def r95(res):
    return (
        1e3 * np.percentile(np.linalg.norm(res[:, :2], axis=1), 95),
        1e3 * np.percentile(np.abs(res[:, 2]), 95),
    )


def usable(st, min_stat=3):
    return len(st.stationing_measurements) >= min_stat and len(st.evaluation_measurements) >= 1


def evaluate_dataset(robot, stations, t_ee_prism, bundle, cfg, dist_name: str):
    n_all = len(stations)
    stations = [st for st in stations if usable(st)]
    print(f"  {len(stations)}/{n_all} usable stations")
    if not stations:
        raise RuntimeError("No usable stations found for dataset; verify --shape.")
    res = []
    for st in stations:
        T = solve_station(robot, st, t_ee_prism, bundle, cfg, dist_name)
        res.append(evaluate_station(robot, st, T, t_ee_prism, bundle, cfg))
    return {"surr": np.concatenate(res)}


def train_for_loss(loss_name: str, holdout, cfg, out_dir: str):
    loss_norm = normalize_loss_name(loss_name)
    ckpt_path = os.path.join(out_dir, f"surrogate_{loss_norm}_ckpt.pt")
    print(f"\n== Training surrogate with loss='{loss_norm}' (holdout={list(holdout)}) ==")
    train_surrogate(
        cfg.npz,
        list(holdout),
        cfg.feature_set,
        ckpt_path,
        loss_type=loss_norm,
        mse_epochs=cfg.mse_epochs,
        df=cfg.df,
        n_ensemble=cfg.ensemble,
        epochs=cfg.epochs,
    )
    return load_surrogate(ckpt_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--urdf", default="data/trailblazer.urdf")
    ap.add_argument("--shape", default="CROSS")
    ap.add_argument("--calibration", default="flat")
    ap.add_argument("--targets", nargs="*", default=ALL_TARGETS)
    ap.add_argument("--holdout", nargs="*", default=["pallet", "outdoor"])
    ap.add_argument("--ckpt", default="surrogate_robust_ckpt.pt")
    ap.add_argument("--train-all-losses", action="store_true",
                    help="call train_surrogate for all 4 losses and evaluate each")
    ap.add_argument("--lodo", action="store_true")
    ap.add_argument("--npz", default="surrogate_train_data.npz")
    ap.add_argument("--feature-set", default="q_tilt")
    ap.add_argument("--loss", default="gaussian-beta", choices=LOSS_CHOICES)
    ap.add_argument("--gtsam-dist", default=None, choices=LOSS_CHOICES,
                    help="distribution used in GTSAM (defaults to --loss)")
    ap.add_argument("--mse-epochs", type=int, default=100)
    ap.add_argument("--df", type=float, default=3.0)
    ap.add_argument("--loss-k", type=float, default=1.345)
    ap.add_argument("--ensemble", type=int, default=3)
    ap.add_argument("--sigma-floor", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=400)
    cfg = ap.parse_args()

    shape = getattr(StationingShape, cfg.shape)
    robot = kp.build_chain_from_urdf(open(cfg.urdf).read())
    _, calib_meas = read_dataset_from_yaml(f"{cfg.data_dir}/{cfg.calibration}.yaml", shape)
    t_ee_prism = calibrate_prism_offset(robot, calib_meas)

    losses_to_run = list(LOSS_CHOICES) if cfg.train_all_losses else [normalize_loss_name(cfg.loss)]
    work_dir = tempfile.mkdtemp(prefix="robust_surr_eval_")
    fixed_bundle = None if (cfg.lodo or cfg.train_all_losses) else load_surrogate(cfg.ckpt)

    for loss_name in losses_to_run:
        dist_name = normalize_loss_name(cfg.gtsam_dist or loss_name)
        trained_bundle = train_for_loss(loss_name, cfg.holdout, cfg, work_dir) if cfg.train_all_losses else None

        table, pooled = {}, []
        for tgt in cfg.targets:
            if cfg.lodo:
                bundle = train_for_loss(loss_name, [tgt], cfg, work_dir)
            elif trained_bundle is not None:
                bundle = trained_bundle
            else:
                bundle = fixed_bundle
                if tgt not in bundle.get("holdout", []):
                    print(f"[warn] '{tgt}' was in training set of {cfg.ckpt}")

            stations, _ = read_dataset_from_yaml(f"{cfg.data_dir}/{tgt}.yaml", shape)
            print(f"[{loss_name} | gtsam={dist_name} | {tgt}]")
            res = evaluate_dataset(robot, stations, t_ee_prism, bundle, cfg, dist_name)
            table[tgt] = r95(res["surr"])
            pooled.append(res["surr"])

        print(f"\n95% error [mm] (xy | z) — mode=surr, loss={loss_name}, gtsam_dist={dist_name}")
        for tgt, (xy, z) in table.items():
            print(f"  {tgt:18s}: {xy:7.1f} | {z:5.1f}")
        all_xy, all_z = r95(np.concatenate(pooled))
        print(f"  {'ALL':18s}: {all_xy:7.1f} | {all_z:5.1f}")