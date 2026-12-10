from functools import partial

import gtsam
import kinpy as kp
import numpy as np
from matplotlib import pyplot as plt

from include.measurement import StationingShape, read_dataset_from_yaml
from surrogate_acc_bridge import load_surrogate, predict_surrogate_acc

# Reuse hand_eye_position_factor from example_handeye.py
from example_handeye import hand_eye_position_factor

SURROGATE_CKPT = "surrogate_acc_ckpt.pt"
CALIBRATION_DATASET_PATH = "data/datasets/flat.yaml"
EVAL_DATASET_PATH = "data/datasets/pallet.yaml"
URDF_PATH = "data/trailblazer.urdf"
USE_GRAVITY_TILT_FACTOR = True

# Accelerometer at rest measures the specific force, i.e. it points "up" (+z world).
# Flip to -1.0 if your sensor reports gravity itself (pointing down).
ACC_SIGN = 1.0
TILT_SIGMA = 0.02      # unit-vector units (~1 deg)
SIGMA_FLOOR = 0.001    # m, same as rigid baseline
WORLD_UP = np.array([0.0, 0.0, 1.0])


def skew(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def gravity_tilt_factor(u_base, this, values, jacobians):
    """Tilt factor: R_world_base * u_base should equal world up.

    :param u_base: unit "up" vector measured by the base accelerometer (base frame)
    :return: 3-vector residual (rank 2: yaw is unobservable from gravity)
    """
    T_world_base = values.atPose3(this.keys()[0])
    R = T_world_base.rotation().matrix()
    if jacobians is not None:
        H = np.zeros((3, 6))
        # right-perturbation T * Exp(xi): d(R u)/d(omega) = -R [u]x ; translation has no effect
        H[:, 0:3] = -R @ skew(u_base)
        jacobians[0] = H
    return R @ u_base - WORLD_UP


def get_acc_base(measurement):
    for attr in ("a_base", "acc_base", "base_acc"):
        val = getattr(measurement, attr, None)
        if val is not None:
            return np.asarray(val, dtype=np.float64).ravel()
    return None


def fk_T_base_ee(robot, measurement) -> np.ndarray:
    joint_config = {n: measurement.joint_states[i] for i, n in enumerate(measurement.joint_names)}
    return robot.forward_kinematics(joint_config)["dsr_link6"].matrix()


def calibrate_prism_offset(robot, calibration_measurements) -> gtsam.Point3:
    """Rigid-model hand-eye calibration of t_ee_prism on the calibration dataset."""
    graph = gtsam.NonlinearFactorGraph()
    T_key = gtsam.symbol("T", 0)
    P_key = gtsam.symbol("P", 0)

    fk_res = robot.forward_kinematics({})
    T_ee_prism = np.linalg.inv(fk_res["dsr_link6"].matrix()) @ fk_res["prism"].matrix()
    t_init = gtsam.Point3(T_ee_prism[0:3, 3])

    init = gtsam.Values()
    init.insert(T_key, gtsam.Pose3())
    init.insert(P_key, t_init)

    graph.add(gtsam.PriorFactorPoint3(P_key, t_init, gtsam.noiseModel.Diagonal.Sigmas([0.05] * 3)))
    noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.001] * 3))
    for m in calibration_measurements:
        T_base_ee = fk_T_base_ee(robot, m)
        graph.add(gtsam.CustomFactor(
            noise, [T_key, P_key],
            partial(hand_eye_position_factor, m.t_plt_prism, gtsam.Pose3(T_base_ee), 0, 1)))

    result = gtsam.GaussNewtonOptimizer(graph, init, gtsam.GaussNewtonParams()).optimize()
    return result.atPoint3(P_key)


def build_and_solve_station_graph(
    robot,
    station,
    t_ee_prism_est: gtsam.Point3,
    surrogate_bundle=None,
    use_tilt: bool = True,
) -> gtsam.Pose3:
    """Solve T_world_base for one station. surrogate_bundle=None -> rigid baseline."""
    graph_eval = gtsam.NonlinearFactorGraph()
    T_world_base_key = gtsam.symbol("T", 0)
    t_ee_prism_key = gtsam.symbol("P", 0)

    initial_estimate = gtsam.Values()
    initial_estimate.insert(T_world_base_key, gtsam.Pose3())
    initial_estimate.insert(t_ee_prism_key, t_ee_prism_est)

    # Freeze calibrated prism offset during stationing
    frozen_prior = gtsam.noiseModel.Diagonal.Sigmas([1e-10] * 3)
    graph_eval.add(gtsam.PriorFactorPoint3(t_ee_prism_key, t_ee_prism_est, frozen_prior))

    rigid_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.001] * 3))
    tilt_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([TILT_SIGMA] * 3))

    for measurement in station.stationing_measurements:
        T_base_ee = fk_T_base_ee(robot, measurement)

        if surrogate_bundle is not None:
            delta_p_base, surr_sigmas = predict_surrogate_acc(surrogate_bundle, measurement)
            T_base_ee = T_base_ee.copy()
            T_base_ee[0:3, 3] += delta_p_base
            # Floor so tight predicted variance cannot over-constrain GTSAM
            noise = gtsam.noiseModel.Diagonal.Sigmas(np.sqrt(surr_sigmas**2 + SIGMA_FLOOR**2))
        else:
            noise = rigid_noise

        graph_eval.add(gtsam.CustomFactor(
            noise, [T_world_base_key, t_ee_prism_key],
            partial(hand_eye_position_factor, measurement.t_plt_prism,
                    gtsam.Pose3(T_base_ee), 0, 1)))

    # Single gravity/tilt factor per station from the mean accelerometer direction
    # (one factor per measurement would multiply its weight by the number of points)
    if use_tilt:
        accs = [a for a in (get_acc_base(m) for m in station.stationing_measurements) if a is not None]
        if accs:
            units = [a / np.linalg.norm(a) for a in accs if np.linalg.norm(a) > 1e-6]
            if units:
                u = np.mean(units, axis=0)
                u = ACC_SIGN * u / np.linalg.norm(u)
                graph_eval.add(gtsam.CustomFactor(
                    tilt_noise, [T_world_base_key], partial(gravity_tilt_factor, u)))

    result = gtsam.GaussNewtonOptimizer(
        graph_eval, initial_estimate, gtsam.GaussNewtonParams()).optimize()
    return result.atPose3(T_world_base_key)


def evaluate_station(robot, station, T_world_base_est, t_ee_prism_est, surrogate_bundle=None):
    """Residuals (total station - predicted prism position) on evaluation measurements."""
    residuals = []
    for em in station.evaluation_measurements:
        T_base_ee = fk_T_base_ee(robot, em)
        if surrogate_bundle is not None:
            delta_p_base, _ = predict_surrogate_acc(surrogate_bundle, em)
            T_base_ee = T_base_ee.copy()
            T_base_ee[0:3, 3] += delta_p_base
        T_world_ee = T_world_base_est * gtsam.Pose3(T_base_ee)
        p_est = T_world_ee.rotation().rotate(t_ee_prism_est) + T_world_ee.translation()
        residuals.append(np.asarray(em.t_plt_prism) - p_est)
    return residuals


def summarize(name, results):
    res = np.concatenate([np.array(r) for r in results.values()])
    r95_xy = np.percentile(np.linalg.norm(res[:, 0:2], axis=1), 95)
    r95_z = np.percentile(np.abs(res[:, 2]), 95)
    print(f"[{name}] 95% xy: {r95_xy*1e3:.1f} mm | 95% z: {r95_z*1e3:.1f} mm | n={len(res)}")
    return res


if __name__ == "__main__":
    robot = kp.build_chain_from_urdf(open(URDF_PATH).read())
    bundle = load_surrogate(SURROGATE_CKPT)

    _, calibration_measurements = read_dataset_from_yaml(
        CALIBRATION_DATASET_PATH, StationingShape.CROSS)
    evaluation_stations, _ = read_dataset_from_yaml(EVAL_DATASET_PATH, StationingShape.CROSS)

    t_ee_prism_est = calibrate_prism_offset(robot, calibration_measurements)
    print(f"Estimated t_ee_prism: {t_ee_prism_est}")

    modes = {  # name: (use_surrogate, use_tilt)
        "rigid": (False, False),
        "rigid+tilt": (False, True),
        "surr": (True, False),
        "surr+tilt": (True, True),
    }
    all_results = {k: {} for k in modes}
    for station in evaluation_stations:
        for name, (use_s, use_t) in modes.items():
            b = bundle if use_s else None
            T_est = build_and_solve_station_graph(robot, station, t_ee_prism_est, b, use_tilt=use_t)
            all_results[name].setdefault(station.height, []).extend(
                evaluate_station(robot, station, T_est, t_ee_prism_est, b))

    summaries = {name: summarize(f"{name:10s}", r) for name, r in all_results.items()}
    results_base, res_base = all_results["rigid"], summaries["rigid"]
    results_surr, res_surr = all_results["surr+tilt"], summaries["surr+tilt"]

    # XY error histograms per height, baseline vs surrogate
    heights = list(results_surr.keys())
    fig, axs = plt.subplots(2, len(heights) + 1, figsize=(3.5 * (len(heights) + 1), 6), squeeze=False)
    for row, (label, results, allres) in enumerate(
            [("Rigid", results_base, res_base), ("Surrogate+acc", results_surr, res_surr)]):
        for i, h in enumerate(heights):
            r = np.array(results[h])
            axs[row, i].hist(np.linalg.norm(r[:, 0:2], axis=1) * 1e3, bins=10, density=True)
            axs[row, i].set_title(f"{label} | {h} m")
        axs[row, -1].hist(np.linalg.norm(allres[:, 0:2], axis=1) * 1e3, bins=10, density=True)
        axs[row, -1].set_title(f"{label} | all")
    for ax in axs.ravel():
        ax.set_xlim([0, 30.0])
        ax.set_ylim([0, 0.2])
        ax.set_xlabel("XY Error [mm]")
    plt.tight_layout()
    plt.show()
