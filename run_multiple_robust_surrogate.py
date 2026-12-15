"""Sweep multiple MLP hidden sizes and robust losses (`surr` mode), with
calibration metrics (ECE, CRPS, Interval Score, NEES/ANEES) and diagnostic plots.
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
from surrogate_acc_bridge import load_surrogate, predict_surrogate_acc
from surrogate_common import calibrate_prism_offset, fit_rigid, prism_in_base, skew
from train_robust_surrogate import LOSS_CHOICES, normalize_loss_name, train_surrogate

ALL_TARGETS = ["pallet", "orthogonal_wood", "wood_left_track", "seesaw", "diagonal_wood", "outdoor"]
DEFAULT_HIDDEN_SIZES = [8, 16, 32, 64]
MODES = {"surr": (True, False)}


# ----------------------------------------------------------------------------- Calibration & Scoring Rules
def _norm_pdf(z):
    return np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)


def _norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))


def gaussian_crps(y, mu, sigma):
    """Exact CRPS for N(mu, sigma^2) [mm]. Lower is better."""
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sigma
    return sigma * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / np.sqrt(np.pi))


def gaussian_interval_score(y, mu, sigma, alpha=0.05):
    """Winkler / Gneiting-Raftery Interval Score for (1 - alpha) central PI [mm]. Lower is better."""
    z_crit = float(np.sqrt(2.0) * erfinv(1.0 - alpha))
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    lo = mu - z_crit * sigma
    hi = mu + z_crit * sigma
    width = hi - lo
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return width + penalty


def regression_ece(y, mu, sigma, n_quantiles=19):
    """Quantile-based Regression ECE (Kuleshov et al., 2018)."""
    ps = np.linspace(0.05, 0.95, n_quantiles)
    zs = np.sqrt(2.0) * erfinv(2.0 * ps - 1.0)
    y = np.asarray(y, dtype=np.float64).ravel()
    mu = np.asarray(mu, dtype=np.float64).ravel()
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64).ravel(), 1e-12)
    emp = np.array([np.mean(y <= mu + z * sigma) for z in zs])
    ece = float(np.mean(np.abs(emp - ps)))
    return ps, emp, ece


# ----------------------------------------------------------------------------- Factor Graph & Reference Pose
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
        m_est = gtsam.noiseModel.mEstimator.Huber.Create(k)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "student-t-fixed-mu":
        t_scale = k * np.sqrt(max(df, 1.0) / (max(df, 1.0) + 2.0))
        m_est = gtsam.noiseModel.mEstimator.Cauchy.Create(t_scale)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "laplace":
        m_est = gtsam.noiseModel.mEstimator.Huber.Create(min(k, 1.345))
        return gtsam.noiseModel.Robust.Create(m_est, base)

    if dist == "cauchy":
        m_est = gtsam.noiseModel.mEstimator.Cauchy.Create(k)
        return gtsam.noiseModel.Robust.Create(m_est, base)

    raise ValueError(f"Unsupported distribution '{dist_name}'")


def prism_points_and_preds(robot, ms, t_ee_prism, bundle, sigma_floor):
    """Returns corrected prism points [m], effective sigmas [m], raw mu [m], and raw s_pred [m]."""
    pts, sig, mus, s_preds = [], [], [], []
    for m in ms:
        p_nom = prism_in_base(robot, m, t_ee_prism)
        dp, s_pred = predict_surrogate_acc(bundle, m)
        s_eff = np.sqrt(s_pred ** 2 + sigma_floor ** 2)
        pts.append(p_nom + dp)
        sig.append(s_eff)
        mus.append(dp)
        s_preds.append(s_pred)
    return np.array(pts), np.array(sig), np.array(mus), np.array(s_preds)


def solve_station_with_cov(robot, station, t_ee_prism, bundle, cfg, dist_name: str):
    ms = station.stationing_measurements
    pts, sig, _, _ = prism_points_and_preds(robot, ms, t_ee_prism, bundle, cfg.sigma_floor)
    meas = np.array([np.asarray(m.t_plt_prism, float) for m in ms])

    R0, t0 = fit_rigid(pts, meas)
    key = gtsam.symbol("T", 0)
    init = gtsam.Values()
    init.insert(key, gtsam.Pose3(gtsam.Rot3(R0), t0))

    g = gtsam.NonlinearFactorGraph()
    for p, z, s in zip(pts, meas, sig):
        noise = build_distribution_noise_model(s, dist_name, df=cfg.df, k=cfg.loss_k)
        g.add(gtsam.CustomFactor(noise, [key], partial(position_factor, p, z)))

    opt_res = gtsam.LevenbergMarquardtOptimizer(g, init).optimize()
    T_est = opt_res.atPose3(key)
    P_est = gtsam.Marginals(g, opt_res).marginalCovariance(key)
    return T_est, P_est


def compute_ground_truth_pose(robot, station, t_ee_prism, bundle, sigma_floor, max_fit_rms=0.03):
    """Reference T_world_base following collect_surrogate_data.py rigid-fit convention."""
    ms = list(station.stationing_measurements) + list(station.evaluation_measurements)
    if len(ms) < 4:
        return None
    pts_base, _, _, _ = prism_points_and_preds(robot, ms, t_ee_prism, bundle, sigma_floor)
    ts_pts = np.array([np.asarray(m.t_plt_prism, float) for m in ms])
    R, t = fit_rigid(pts_base, ts_pts)
    gt_base = (ts_pts - t) @ R
    rms = float(np.sqrt(((gt_base - pts_base) ** 2).sum(1).mean()))
    if rms > max_fit_rms:
        return None
    return gtsam.Pose3(gtsam.Rot3(R), t)


def pose_nees(T_est: gtsam.Pose3, P_est: np.ndarray, T_true: gtsam.Pose3, translation_only=False):
    err_6d = gtsam.Pose3.Logmap(T_true.between(T_est))
    if translation_only:
        e, P = err_6d[3:6], P_est[3:6, 3:6]
    else:
        e, P = err_6d, P_est
    return float(e.T @ np.linalg.solve(P, e))


def evaluate_station_with_metrics(robot, station, T_est, P_est, T_true, t_ee_prism, bundle, cfg):
    """Returns evaluation residuals [m], DNN errors/sigmas [m], and station NEES (6D & 3D)."""
    eval_ms = station.evaluation_measurements
    pts_eval, _, mu_eval, sig_eval = prism_points_and_preds(robot, eval_ms, t_ee_prism, bundle, cfg.sigma_floor)
    R, t = T_est.rotation().matrix(), np.asarray(T_est.translation(), float).ravel()
    est_meas = pts_eval @ R.T + t
    eval_res = np.array([np.asarray(m.t_plt_prism, float) for m in eval_ms]) - est_meas

    # Label-space surrogate error in base frame: (t_plt_prism in base) - (p_nom + dp)
    ts_eval_base = (np.array([np.asarray(m.t_plt_prism, float) for m in eval_ms]) - t) @ R
    p_nom_eval = np.array([prism_in_base(robot, m, t_ee_prism) for m in eval_ms])
    y_true_res = ts_eval_base - p_nom_eval
    dnn_err = y_true_res - mu_eval

    nees_6d = pose_nees(T_est, P_est, T_true, translation_only=False) if T_true is not None else np.nan
    nees_3d = pose_nees(T_est, P_est, T_true, translation_only=True) if T_true is not None else np.nan
    return eval_res, dnn_err, sig_eval, nees_6d, nees_3d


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

    eval_res_all, dnn_err_all, dnn_sig_all, n6_all, n3_all = [], [], [], [], []
    for st in stations:
        T_est, P_est = solve_station_with_cov(robot, st, t_ee_prism, bundle, cfg, dist_name)
        T_true = compute_ground_truth_pose(robot, st, t_ee_prism, bundle, cfg.sigma_floor)
        ev_r, d_err, d_sig, n6, n3 = evaluate_station_with_metrics(
            robot, st, T_est, P_est, T_true, t_ee_prism, bundle, cfg
        )
        eval_res_all.append(ev_r)
        dnn_err_all.append(d_err)
        dnn_sig_all.append(d_sig)
        if np.isfinite(n6):
            n6_all.append(n6)
        if np.isfinite(n3):
            n3_all.append(n3)

    return {
        "eval_res": np.concatenate(eval_res_all),
        "dnn_err": np.concatenate(dnn_err_all),
        "dnn_sig": np.concatenate(dnn_sig_all),
        "nees_6d": np.asarray(n6_all, dtype=np.float64),
        "nees_3d": np.asarray(n3_all, dtype=np.float64),
    }


def train_for_hidden_and_loss(hidden: int, loss_name: str, holdout, cfg, out_dir: str):
    loss_norm = normalize_loss_name(loss_name)
    ckpt_path = os.path.join(out_dir, f"surrogate_h{hidden}_{loss_norm}.pt")
    print(f"\n== Training hidden={hidden}, loss='{loss_norm}' (holdout={list(holdout)}) ==")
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
        hidden=hidden,
    )
    return load_surrogate(ckpt_path)


# ----------------------------------------------------------------------------- Plotting
def plot_rms_vs_fg95(rows, out_png="model_rms_vs_fg95_scatter.png"):
    """Scatter plot: x = model RMS [mm], y = factor graph 95% error [mm], size = hidden dim."""
    markers = {
        "gaussian-beta": "o",
        "student-t-fixed-mu": "s",
        "laplace": "^",
        "cauchy": "D",
    }
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for loss_name in sorted({r["loss"] for r in rows}):
        sub = [r for r in rows if r["loss"] == loss_name]
        ax.scatter(
            [r["rms_mm"] for r in sub],
            [r["fg95_mm"] for r in sub],
            s=[r["hidden"] * 1.4 for r in sub],
            marker=markers.get(loss_name, "o"),
            alpha=0.82,
            edgecolors="black",
            linewidths=0.7,
            label=loss_name,
        )
        for r in sub:
            ax.annotate(
                f"h={r['hidden']}",
                (r["rms_mm"], r["fg95_mm"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )
    ax.set_xlabel("Surrogate Model Residual RMS [mm]")
    ax.set_ylabel("Factor Graph 95% XY Error [mm]")
    ax.set_title("Model RMS vs. Factor Graph 95% Error (Size = Hidden Dim)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Loss Function", loc="best")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_calibration_and_scoring(records, out_dir):
    """Plot reliability diagrams/ECE, CRPS, 95% Interval Score, and NEES/ANEES across losses."""
    losses = sorted({r["loss"] for r in records})

    # 1. Reliability Diagram + CRPS & 95% Interval Score
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal")
    for ln in losses:
        sub = [r for r in records if r["loss"] == ln]
        err_mm = np.concatenate([r["dnn_err"] * 1e3 for r in sub]).ravel()
        sig_mm = np.concatenate([r["dnn_sig"] * 1e3 for r in sub]).ravel()
        ps, emp, ece = regression_ece(err_mm, np.zeros_like(err_mm), sig_mm)
        ax.plot(ps, emp, marker="o", ms=3.5, label=f"{ln} (ECE={ece:.3f})")
    ax.set_xlabel("Nominal Quantile")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("DNN Reliability Diagram & Regression ECE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    for ax_idx, (metric_fn, title, ylabel) in enumerate([
        (gaussian_crps, "DNN Continuous Ranked Probability Score", "Mean CRPS [mm] (lower = better)"),
        (gaussian_interval_score, "DNN 95% Winkler Interval Score", "Mean Interval Score [mm] (lower = better)"),
    ], start=1):
        ax = axes[ax_idx]
        means = []
        for ln in losses:
            sub = [r for r in records if r["loss"] == ln]
            err_mm = np.concatenate([r["dnn_err"] * 1e3 for r in sub]).ravel()
            sig_mm = np.concatenate([r["dnn_sig"] * 1e3 for r in sub]).ravel()
            means.append(float(np.mean(metric_fn(err_mm, np.zeros_like(err_mm), sig_mm))))
        ax.bar(losses, means)
        ax.set_xticklabels(losses, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "calibration_ece_crps_interval.png"), dpi=180)
    plt.close(fig)

    # 2. Factor Graph NEES / ANEES (3D translation & 6D Pose3)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, key, dof, title in [
        (axes[0], "nees_3d", 3, "Factor Graph Translation ANEES (d = 3)"),
        (axes[1], "nees_6d", 6, "Factor Graph Full Pose3 ANEES (d = 6)"),
    ]:
        anees_vals, counts = [], []
        for ln in losses:
            vals = np.concatenate([r[key] for r in records if r["loss"] == ln and len(r[key]) > 0])
            anees_vals.append(float(np.mean(vals)) if len(vals) else np.nan)
            counts.append(len(vals))
        ax.bar(losses, anees_vals)
        ax.axhline(dof, color="k", ls="--", lw=1.2, label=f"Ideal ANEES = {dof}")
        m_med = int(np.median([c for c in counts if c > 0])) if any(c > 0 for c in counts) else 0
        if m_med > 0:
            lo_b = chi2.ppf(0.025, dof * m_med) / m_med
            hi_b = chi2.ppf(0.975, dof * m_med) / m_med
            ax.axhspan(lo_b, hi_b, color="green", alpha=0.12, label=f"95% chi^2 band (M={m_med})")
        ax.set_yscale("log")
        ax.set_xticklabels(losses, rotation=20, ha="right")
        ax.set_ylabel("ANEES (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "graph_nees_anees.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--urdf", default="data/trailblazer.urdf")
    ap.add_argument("--shape", default="CROSS")
    ap.add_argument("--calibration", default="flat")
    ap.add_argument("--targets", nargs="*", default=ALL_TARGETS)
    ap.add_argument("--holdout", nargs="*", default=["pallet", "outdoor"])
    ap.add_argument("--hidden-sizes", nargs="+", type=int, default=DEFAULT_HIDDEN_SIZES)
    ap.add_argument("--losses", nargs="+", default=list(LOSS_CHOICES), choices=LOSS_CHOICES)
    ap.add_argument("--lodo", action="store_true")
    ap.add_argument("--npz", default="surrogate_train_data.npz")
    ap.add_argument("--feature-set", default="q_tilt")
    ap.add_argument("--mse-epochs", type=int, default=100)
    ap.add_argument("--df", type=float, default=3.0)
    ap.add_argument("--loss-k", type=float, default=1.345)
    ap.add_argument("--ensemble", type=int, default=3)
    ap.add_argument("--sigma-floor", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out-dir", default="eval_robust_outputs")
    cfg = ap.parse_args()

    os.makedirs(cfg.out_dir, exist_ok=True)
    shape = getattr(StationingShape, cfg.shape)
    robot = kp.build_chain_from_urdf(open(cfg.urdf).read())
    _, calib_meas = read_dataset_from_yaml(f"{cfg.data_dir}/{cfg.calibration}.yaml", shape)
    t_ee_prism = calibrate_prism_offset(robot, calib_meas)

    work_dir = tempfile.mkdtemp(prefix="multi_dnn_surr_")
    results_grid = {}
    records = []

    for hidden in cfg.hidden_sizes:
        for loss_name in cfg.losses:
            loss_norm = normalize_loss_name(loss_name)
            fixed_bundle = None if cfg.lodo else train_for_hidden_and_loss(
                hidden, loss_norm, cfg.holdout, cfg, work_dir
            )
            pooled_res, pooled_err, pooled_sig, pooled_n6, pooled_n3 = [], [], [], [], []
            for tgt in cfg.targets:
                bundle = (
                    train_for_hidden_and_loss(hidden, loss_norm, [tgt], cfg, work_dir)
                    if cfg.lodo
                    else fixed_bundle
                )
                stations, _ = read_dataset_from_yaml(f"{cfg.data_dir}/{tgt}.yaml", shape)
                print(f"[hidden={hidden} | loss={loss_norm} | {tgt}]")
                ds_out = evaluate_dataset(robot, stations, t_ee_prism, bundle, cfg, loss_norm)
                pooled_res.append(ds_out["eval_res"])
                pooled_err.append(ds_out["dnn_err"])
                pooled_sig.append(ds_out["dnn_sig"])
                if len(ds_out["nees_6d"]):
                    pooled_n6.append(ds_out["nees_6d"])
                if len(ds_out["nees_3d"]):
                    pooled_n3.append(ds_out["nees_3d"])

            res_cat = np.concatenate(pooled_res)
            err_cat = np.concatenate(pooled_err)
            sig_cat = np.concatenate(pooled_sig)
            n6_cat = np.concatenate(pooled_n6) if pooled_n6 else np.array([])
            n3_cat = np.concatenate(pooled_n3) if pooled_n3 else np.array([])

            xy95, z95 = r95(res_cat)
            rms_mm = float(1e3 * np.sqrt((err_cat ** 2).sum(1).mean()))
            _, _, ece = regression_ece(err_cat.ravel() * 1e3, np.zeros(err_cat.size), sig_cat.ravel() * 1e3)
            crps_mm = float(np.mean(gaussian_crps(err_cat.ravel() * 1e3, np.zeros(err_cat.size), sig_cat.ravel() * 1e3)))
            is_mm = float(np.mean(gaussian_interval_score(err_cat.ravel() * 1e3, np.zeros(err_cat.size), sig_cat.ravel() * 1e3, 0.05)))
            anees_3d = float(np.mean(n3_cat)) if len(n3_cat) else np.nan
            anees_6d = float(np.mean(n6_cat)) if len(n6_cat) else np.nan

            results_grid[(hidden, loss_norm)] = {
                "xy95": xy95,
                "z95": z95,
                "rms_mm": rms_mm,
                "ece": ece,
                "crps_mm": crps_mm,
                "is_mm": is_mm,
                "anees_3d": anees_3d,
                "anees_6d": anees_6d,
            }
            records.append({
                "hidden": hidden,
                "loss": loss_norm,
                "dnn_err": err_cat,
                "dnn_sig": sig_cat,
                "nees_6d": n6_cat,
                "nees_3d": n3_cat,
            })

    print("\nSummary 95% error [mm] (xy | z) — mode=surr")
    header = f"{'hidden':>8s}" + "".join(f"{ln:>18s}" for ln in cfg.losses)
    print(header)
    for hidden in cfg.hidden_sizes:
        row_str = f"{hidden:8d}"
        for loss_name in cfg.losses:
            entry = results_grid[(hidden, normalize_loss_name(loss_name))]
            row_str += f"{entry['xy95']:8.1f} |{entry['z95']:6.1f}  "
        print(row_str)

    print("\nCalibration & Proper Scoring Summary (pooled across targets)")
    print(f"{'hidden':>6s} {'loss':>18s} {'RMS[mm]':>8s} {'ECE':>7s} {'CRPS[mm]':>9s} {'IS95[mm]':>9s} {'ANEES3':>8s} {'ANEES6':>8s}")
    for hidden in cfg.hidden_sizes:
        for loss_name in cfg.losses:
            ln = normalize_loss_name(loss_name)
            e = results_grid[(hidden, ln)]
            print(
                f"{hidden:6d} {ln:>18s} {e['rms_mm']:8.2f} {e['ece']:7.3f} "
                f"{e['crps_mm']:9.3f} {e['is_mm']:9.2f} {e['anees_3d']:8.2f} {e['anees_6d']:8.2f}"
            )

    rows = [
        {
            "hidden": hidden,
            "loss": normalize_loss_name(loss_name),
            "rms_mm": results_grid[(hidden, normalize_loss_name(loss_name))]["rms_mm"],
            "fg95_mm": results_grid[(hidden, normalize_loss_name(loss_name))]["xy95"],
        }
        for hidden in cfg.hidden_sizes
        for loss_name in cfg.losses
    ]
    plot_rms_vs_fg95(rows, out_png=os.path.join(cfg.out_dir, "model_rms_vs_fg95_scatter.png"))
    plot_calibration_and_scoring(records, cfg.out_dir)
