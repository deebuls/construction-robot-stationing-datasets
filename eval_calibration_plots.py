"""End-to-end calibration & proper-scoring evaluation for DNN outputs and GTSAM/EKF poses.

Uses the exact T_world_base convention from collect_surrogate_data.py:
  T_world_base = (R, t) such that ts_pts ~= fk_pts @ R.T + t.

Generates:
  1. fig1_dnn_reliability_ece.png     : Reliability diagram + Regression ECE + binned MSE vs sigma^2
  2. fig2_dnn_crps_interval.png       : CRPS & 95% Winkler Interval Score across datasets & baselines
  3. fig3_graph_nees_anees.png        : Per-station NEES & dataset ANEES with 95% chi^2 bounds
  4. fig4_calibration_ablation.png    : Why calibration (not just variance) matters:
                                        NLL / CRPS / Interval Score / ANEES / r95 trade-off curve
"""
import argparse
import math
import os
import tempfile
from functools import partial

import gtsam
import kinpy as kp
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfinv
from scipy.stats import chi2

from include.measurement import StationingShape, read_dataset_from_yaml
from run_surrogate_acc_eval import (
    ALL_TARGETS,
    MODES,
    gravity_tilt_factor,
    mean_up_vector,
    position_factor,
    prism_points,
    r95,
)
from surrogate_acc_bridge import load_surrogate, predict_from_features
from surrogate_common import calibrate_prism_offset, fit_rigid, prism_in_base
from train_surrogate import make_X, train_surrogate


# ----------------------------------------------------------------------------- Proper Scoring Rules & ECE
def _norm_pdf(z):
    return np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)


def _norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))


def gaussian_crps(y, mu, sigma):
    """Exact Continuous Ranked Probability Score for N(mu, sigma^2) [mm]. Lower is better."""
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / np.sqrt(np.pi))


def gaussian_interval_score(y, mu, sigma, alpha=0.05):
    """Winkler / Gneiting-Raftery Interval Score for (1 - alpha) central PI [mm]. Lower is better."""
    z_crit = float(np.sqrt(2.0) * erfinv(1.0 - alpha))
    lo = mu - z_crit * sigma
    hi = mu + z_crit * sigma
    width = hi - lo
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return width + penalty


def regression_ece(y, mu, sigma, n_quantiles=19):
    """Quantile-based Regression ECE (Kuleshov et al., 2018)."""
    ps = np.linspace(0.05, 0.95, n_quantiles)
    zs = np.sqrt(2.0) * erfinv(2.0 * ps - 1.0)
    emp = np.array([np.mean(y <= mu + z * sigma) for z in zs])
    ece = float(np.mean(np.abs(emp - ps)))
    return ps, emp, ece


def fit_temperature_scale(y_val, mu_val, sig_val):
    """1-parameter post-hoc variance temperature tau minimizing Gaussian NLL on validation waypoints."""
    taus = np.linspace(0.3, 3.0, 271)
    nlls = [np.mean(np.log(t * sig_val) + 0.5 * ((y_val - mu_val) / (t * sig_val)) ** 2) for t in taus]
    return float(taus[int(np.argmin(nlls))])


# ----------------------------------------------------------------------------- Reference T_world_base_true
def compute_ground_truth_pose(robot, station, t_ee_prism, bundle=None, max_fit_rms=0.03):
    """Reproduces collect_surrogate_data.py's T_world_base = (R, t) per station.

    Uses evaluation_measurements alone if >= 4 points exist (statistically independent of the
    stationing solve); otherwise pools stationing + evaluation as in collect_surrogate_data.py.
    """
    eval_ms = list(station.evaluation_measurements)
    stat_ms = list(station.stationing_measurements)
    ref_ms = eval_ms if len(eval_ms) >= 4 else (stat_ms + eval_ms)
    if len(ref_ms) < 4:
        return None

    if bundle is None:
        pts_base = np.array([prism_in_base(robot, m, t_ee_prism) for m in ref_ms])
    else:
        pts_base, _ = prism_points(robot, ref_ms, t_ee_prism, bundle, sigma_floor=0.0)
    ts_pts = np.array([np.asarray(m.t_plt_prism, float) for m in ref_ms])

    R, t = fit_rigid(pts_base, ts_pts)
    gt_base = (ts_pts - t) @ R
    rms = float(np.sqrt(((gt_base - pts_base) ** 2).sum(1).mean()))
    if rms > max_fit_rms:
        return None
    return gtsam.Pose3(gtsam.Rot3(R), t)


# ----------------------------------------------------------------------------- GTSAM Station Solve + Covariance
def solve_station_with_cov(robot, station, t_ee_prism, bundle, use_tilt, cfg, sig_scale=1.0):
    ms = station.stationing_measurements
    pts, sig = prism_points(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    sig = sig * sig_scale
    meas = np.array([np.asarray(m.t_plt_prism, float) for m in ms])

    R0, t0 = fit_rigid(pts, meas)
    key = gtsam.symbol("T", 0)
    init = gtsam.Values()
    init.insert(key, gtsam.Pose3(gtsam.Rot3(R0), t0))

    g = gtsam.NonlinearFactorGraph()
    for p, z, s in zip(pts, meas, sig):
        g.add(gtsam.CustomFactor(gtsam.noiseModel.Diagonal.Sigmas(s), [key], partial(position_factor, p, z)))
    if use_tilt:
        u = mean_up_vector(ms, cfg.acc_sign)
        if u is not None:
            g.add(gtsam.CustomFactor(
                gtsam.noiseModel.Diagonal.Sigmas([cfg.tilt_sigma] * 3),
                [key], partial(gravity_tilt_factor, u),
            ))

    result = gtsam.LevenbergMarquardtOptimizer(g, init).optimize()
    T_est = result.atPose3(key)
    P_est = gtsam.Marginals(g, result).marginalCovariance(key)  # 6x6: [rot(3), trans(3)]
    return T_est, P_est


def pose_nees(T_est: gtsam.Pose3, P_est: np.ndarray, T_true: gtsam.Pose3, translation_only=False):
    """NEES = e^T P^{-1} e in GTSAM local Pose3 tangent space (6D) or translation block (3D)."""
    err_6d = gtsam.Pose3.Logmap(T_true.between(T_est))
    if translation_only:
        e, P = err_6d[3:6], P_est[3:6, 3:6]
    else:
        e, P = err_6d, P_est
    return float(e.T @ np.linalg.solve(P, e))


# ----------------------------------------------------------------------------- DNN Plots (Fig 1 & Fig 2)
def plot_dnn_calibration(npz_path, ckpt_path, out_dir):
    d = dict(np.load(npz_path, allow_pickle=False))
    bundle = load_surrogate(ckpt_path)
    X = make_X(d, bundle["feature_set"])
    Y = d["y"].astype(np.float64) * 1e3  # [mm]
    ds = d["dataset"]

    mu_m, sig_m = predict_from_features(bundle, X)
    mu, sig = mu_m * 1e3, sig_m * 1e3  # [mm]

    holdout_mask = np.isin(ds, bundle["holdout"]) if bundle["holdout"] else np.ones(len(ds), bool)
    train_mask = ~holdout_mask if np.any(~holdout_mask) else np.ones(len(ds), bool)

    tau = fit_temperature_scale(Y[train_mask], mu[train_mask], sig[train_mask])
    const_sig = np.full_like(sig, np.sqrt(np.mean((Y[train_mask] - mu[train_mask]) ** 2)))

    variants = {
        f"Temp-Calibrated Ensemble (tau={tau:.2f})": tau * sig,
        "Raw Heteroscedastic Ensemble": sig,
        "Constant Sigma (homoscedastic)": const_sig,
        "Over-confident (0.35x sigma)": 0.35 * sig,
        "Under-confident (2.5x sigma)": 2.5 * sig,
    }

    # --- Fig 1: Reliability Diagram + Binned Variance Tracking ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    for label, s in variants.items():
        ps, emp, ece = regression_ece(Y[holdout_mask].ravel(), mu[holdout_mask].ravel(), s[holdout_mask].ravel())
        ax.plot(ps, emp, marker="o", ms=3.5, label=f"{label} (ECE={ece:.3f})")
    ax.set_xlabel("Expected Cumulative Probability (Nominal)")
    ax.set_ylabel("Empirical Cumulative Frequency (Observed)")
    ax.set_title("DNN Reliability Diagram (Held-out Datasets)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    err_sq = ((Y[holdout_mask] - mu[holdout_mask]) ** 2).ravel()
    pred_var = ((tau * sig[holdout_mask]) ** 2).ravel()
    edges = np.quantile(pred_var, np.linspace(0, 1, 11))
    bx, by, berr = [], [], []
    for b in range(10):
        m = (pred_var >= edges[b]) & (pred_var <= edges[b + 1] if b == 9 else pred_var < edges[b + 1])
        if np.any(m):
            bx.append(np.mean(pred_var[m]))
            by.append(np.mean(err_sq[m]))
            berr.append(np.std(err_sq[m]) / np.sqrt(np.sum(m)))
    lim = max(max(bx), max(by)) * 1.15
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="Ideal: $\\mathrm{MSE} = \\hat{\\sigma}^2$")
    ax.errorbar(bx, by, yerr=berr, fmt="o-", capsize=3, label="Calibrated Ensemble Bins")
    ax.set_xlabel("Mean Predicted Variance $\\hat{\\sigma}^2$ [$\\mathrm{mm}^2$]")
    ax.set_ylabel("Empirical MSE [$\\mathrm{mm}^2$]")
    ax.set_title("Heteroscedastic Variance Calibration (Binned)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_dnn_reliability_ece.png"), dpi=200)
    plt.close(fig)

    # --- Fig 2: CRPS & Winkler Interval Score ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    datasets = list(np.unique(ds))
    x = np.arange(len(datasets))
    w = 0.16
    for idx, (label, s) in enumerate(variants.items()):
        crps_vals = [np.mean(gaussian_crps(Y[ds == dname], mu[ds == dname], s[ds == dname])) for dname in datasets]
        is_vals = [np.mean(gaussian_interval_score(Y[ds == dname], mu[ds == dname], s[ds == dname], 0.05))
                   for dname in datasets]
        off = (idx - 2.0) * w
        axes[0].bar(x + off, crps_vals, w, label=label)
        axes[1].bar(x + off, is_vals, w, label=label)

    for ax, title, ylabel in [
        (axes[0], "Continuous Ranked Probability Score (CRPS)", "Mean CRPS [mm] (lower = better)"),
        (axes[1], "95% Winkler Interval Score (Coverage + Sharpness)", "Mean Interval Score [mm] (lower = better)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_dnn_crps_interval.png"), dpi=200)
    plt.close(fig)
    return tau


# ----------------------------------------------------------------------------- Graph NEES/ANEES & Tradeoff (Fig 3 & 4)
def plot_graph_nees_and_tradeoff(robot, t_ee_prism, cfg, out_dir):
    all_nees_6d = {m: {} for m in MODES}
    all_nees_3d = {m: {} for m in MODES}

    # Also test variance scaling sweep on surr+tilt to prove calibration (not just variance) matters
    scales = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    sweep_anees_3d, sweep_r95_xy, sweep_r95_z = [], [], []
    pooled_stations = []

    for tgt in cfg.targets:
        if cfg.lodo:
            ck = os.path.join(tempfile.gettempdir(), f"surrogate_lodo_{tgt}.pt")
            if not os.path.exists(ck):
                train_surrogate(cfg.npz, [tgt], cfg.feature_set, ck, n_ensemble=cfg.ensemble, verbose=False)
            bundle = load_surrogate(ck)
        else:
            bundle = load_surrogate(cfg.ckpt)

        stations, _ = read_dataset_from_yaml(f"{cfg.data_dir}/{tgt}.yaml", getattr(StationingShape, cfg.shape))
        valid_pairs = []
        for st in stations:
            T_true = compute_ground_truth_pose(robot, st, t_ee_prism, bundle=bundle)
            if T_true is not None:
                valid_pairs.append((st, T_true, bundle))
                pooled_stations.append((st, T_true, bundle))

        for mode, (use_s, use_t) in MODES.items():
            b = bundle if use_s else None
            n6, n3 = [], []
            for st, T_true, _ in valid_pairs:
                T_est, P_est = solve_station_with_cov(robot, st, t_ee_prism, b, use_t, cfg, sig_scale=1.0)
