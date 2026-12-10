"""Check the surrogate directly, without GTSAM: does it reduce the Kabsch residuals on unseen data?"""
import numpy as np
import torch
from collect_surrogate_data import extract_features_and_targets, URDF_PATH, TRAIN_FILES
from surrogate_acc_bridge import load_surrogate

CKPT = "surrogate_ckpt.pt"
TEST_FILES = {"pallet (unseen)": ["data/datasets/pallet.yaml"]}
TEST_FILES.update({f"train: {p.split('/')[-1]}": [p] for p in TRAIN_FILES})

model, x_mean, x_std, device = load_surrogate(CKPT)


def r95(Y):
    return (np.percentile(np.linalg.norm(Y[:, :2], axis=1), 95) * 1e3,
            np.percentile(np.abs(Y[:, 2]), 95) * 1e3)


for name, files in TEST_FILES.items():
    X, Y = extract_features_and_targets(files, URDF_PATH)
    Xn = (X.astype(np.float32) - x_mean) / (x_std + 1e-8)
    with torch.no_grad():
        mean, _ = model(torch.from_numpy(Xn).to(device))
    pred = mean.cpu().numpy()
    xy0, z0 = r95(Y)
    xy1, z1 = r95(Y - pred)
    zmax = np.abs(Xn).max(axis=0)
    print(f"{name:32s} n={len(X):4d} | raw xy/z R95 {xy0:5.1f}/{z0:5.1f} mm"
          f" -> after surrogate {xy1:5.1f}/{z1:5.1f} mm | max |z-score| of inputs {zmax.max():.1f}")
    if name.startswith("pallet"):
        print("   per-feature max |z-score| on pallet:", np.round(zmax, 1))
