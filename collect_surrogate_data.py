"""Collect (features, residual) pairs for the deflection surrogate.

Fixes vs. the first version:
  * labels use the CALIBRATED prism offset (same one used at inference), not the URDF's nominal one
  * the rigid fit direction is explicit and sanity-checked (residual RMS is printed per dataset)
  * raw quantities are stored (not features) so feature sets can be changed without re-collecting
  * dataset / station / waypoint ids are stored to allow leave-one-dataset-out and waypoint splits
"""
import argparse

import kinpy as kp
import numpy as np

from include.measurement import StationingShape, read_dataset_from_yaml
from surrogate_common import (calibrate_prism_offset, fit_rigid, get_acc_base, get_acc_column,
                              joint_vector, prism_in_base)

DATASETS = ["flat", "pallet", "orthogonal_wood", "wood_left_track", "seesaw", "diagonal_wood", "outdoor"]


def collect(data_dir, urdf_path, shape_name, calibration="flat", max_fit_rms=0.03):
    shape = getattr(StationingShape, shape_name)
    robot = kp.build_chain_from_urdf(open(urdf_path).read())

    _, calib_meas = read_dataset_from_yaml(f"{data_dir}/{calibration}.yaml", shape)
    t_ee_prism = calibrate_prism_offset(robot, calib_meas)
    print(f"calibrated t_ee_prism = {t_ee_prism}")

    rows = {k: [] for k in ["q", "a_base", "a_col", "y", "dataset", "station", "waypoint", "is_stationing"]}
    joint_names, wp_ids = None, {}

    for name in DATASETS:
        stations, _ = read_dataset_from_yaml(f"{data_dir}/{name}.yaml", shape)
        rms_all = []
        for si, station in enumerate(stations):
            ms = [(m, True) for m in station.stationing_measurements] + \
                 [(m, False) for m in station.evaluation_measurements]
            if len(ms) < 4:
                continue
            fk_pts = np.array([prism_in_base(robot, m, t_ee_prism) for m, _ in ms])
            ts_pts = np.array([np.asarray(m.t_plt_prism, float) for m, _ in ms])

            # Fit T_world_base: ts ~= R @ fk + t  (fk in base frame -> world).
            R, t = fit_rigid(fk_pts, ts_pts)
            gt_base = (ts_pts - t) @ R          # = R^T (ts - t), i.e. total-station points in base frame
            res = gt_base - fk_pts              # deflection residual in the base frame [m]
            rms = float(np.sqrt((res ** 2).sum(1).mean()))
            rms_all.append(rms)
            if rms > max_fit_rms:
                print(f"  [warn] {name} station {si}: fit RMS {rms*1e3:.1f} mm -- skipped")
                continue

            for (m, is_stat), r in zip(ms, res):
                q = joint_vector(m)
                joint_names = joint_names or list(m.joint_names)
                key = tuple(np.round(q, 3))
                wp = wp_ids.setdefault(key, len(wp_ids))
                rows["q"].append(q)
                rows["a_base"].append(get_acc_base(m))
                rows["a_col"].append(get_acc_column(m))
                rows["y"].append(r)
                rows["dataset"].append(name)
                rows["station"].append(si)
                rows["waypoint"].append(wp)
                rows["is_stationing"].append(is_stat)
        print(f"{name:16s} stations={len(rms_all):3d}  mean residual RMS after rigid fit = "
              f"{1e3*np.mean(rms_all):.2f} mm   (expect a few mm; ~50+ mm means a frame/direction bug)")

    out = {k: np.asarray(v) for k, v in rows.items()}
    out["joint_names"] = np.asarray(joint_names)
    out["t_ee_prism"] = t_ee_prism
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--urdf", default="data/trailblazer.urdf")
    ap.add_argument("--shape", default="CROSS", help="StationingShape member; the paper uses the square one")
    ap.add_argument("--out", default="surrogate_train_data.npz")
    a = ap.parse_args()
    d = collect(a.data_dir, a.urdf, a.shape)
    np.savez(a.out, **d)
    print(f"saved {len(d['y'])} samples, {len(set(d['waypoint'].tolist()))} unique waypoints -> {a.out}")
