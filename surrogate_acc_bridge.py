import numpy as np
import torch
from train_surrogate import DeflectionSurrogateMLP


def extract_feature_vector(measurement) -> np.ndarray:
    """Feature vector [q, a_base, a_column] -- must match collect_surrogate_data.py."""
    q = np.asarray(measurement.joint_states, dtype=np.float32).ravel()
    a_base = np.asarray(measurement.a_base, dtype=np.float32).ravel()
    a_column = np.asarray(measurement.a_column, dtype=np.float32).ravel()
    return np.concatenate([q, a_base, a_column], axis=0)


def load_surrogate(ckpt_path: str, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DeflectionSurrogateMLP(in_dim=int(ckpt["in_dim"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return (
        model,
        np.asarray(ckpt["x_mean"], dtype=np.float32),
        np.asarray(ckpt["x_std"], dtype=np.float32),
        device,
    )


def predict_surrogate_acc(bundle, measurement):
    model, x_mean, x_std, device = bundle
    feat = extract_feature_vector(measurement)
    if feat.shape[0] != x_mean.shape[0]:
        raise ValueError(
            f"Feature dim mismatch: got {feat.shape[0]} from measurement, "
            f"expected {x_mean.shape[0]} from checkpoint."
        )
    x_norm = (feat - x_mean) / (x_std + 1e-8)
    with torch.no_grad():
        mean, logvar = model(torch.from_numpy(x_norm).unsqueeze(0).to(device))
    delta_p_base = mean.squeeze(0).cpu().numpy().astype(np.float64)
    sigmas = np.exp(0.5 * logvar.squeeze(0).cpu().numpy()).astype(np.float64)
    return delta_p_base, sigmas


