import kinpy as kp
import numpy as np
from include.kabsch import kabsch
from include.measurement import StationingShape, read_dataset_from_yaml

URDF_PATH = "data/trailblazer.urdf"
TRAIN_FILES = [
    "data/datasets/flat.yaml",
    "data/datasets/wood_left_track.yaml",
    "data/datasets/seesaw.yaml",
    "data/datasets/diagonal_wood.yaml",
    "data/datasets/orthogonal_wood.yaml",
]


def extract_features_and_targets(yaml_paths: list[str], urdf_path: str):
    robot = kp.build_chain_from_urdf(open(urdf_path).read())
    X_list, Y_list = [], []

    for path in yaml_paths:
        stations, _ = read_dataset_from_yaml(path, StationingShape.CROSS)
        for station in stations:
            all_meas = list(station.stationing_measurements) + list(
                station.evaluation_measurements
            )
            if len(all_meas) < 4:
                continue

            fk_pts = []
            plt_pts = []
            x_vecs = []

            for m in all_meas:
                q_dict = {
                    name: m.joint_states[i] for i, name in enumerate(m.joint_names)
                }
                fk_res = robot.forward_kinematics(q_dict)
                t_base_fk = fk_res["prism"].matrix()[0:3, 3]

                fk_pts.append(t_base_fk)
                plt_pts.append(np.asarray(m.t_plt_prism, dtype=np.float64))
                q_vec = np.asarray(m.joint_states, dtype=np.float32).ravel()
                a_base = np.asarray(m.a_base, dtype=np.float32).ravel()
                a_column = np.asarray(m.a_column, dtype=np.float32).ravel()
                x_vecs.append(np.concatenate([q_vec, a_base, a_column]))

            fk_pts = np.asarray(fk_pts)
            plt_pts = np.asarray(plt_pts)

            # Map total-station points into base frame to isolate deflection residuals
            R_base_plt, t_base_plt, _ = kabsch(fk_pts, plt_pts, scale=False)
            gt_base_pts = (R_base_plt @ plt_pts.T).T + t_base_plt
            residuals = (gt_base_pts - fk_pts).astype(np.float32)

            for x, res in zip(x_vecs, residuals):
                # Append accelerometer fields here if exposed on `m` (e.g. m.acc_base, m.acc_tip)
                X_list.append(x)
                Y_list.append(res)

    return np.asarray(X_list), np.asarray(Y_list)


if __name__ == "__main__":
    X, Y = extract_features_and_targets(TRAIN_FILES, URDF_PATH)
    np.savez("surrogate_train_data.npz", X=X, Y=Y)
    print(f"Saved {len(X)} samples: X={X.shape}, Y={Y.shape}")
