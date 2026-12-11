"""Model definition + inference bridge. Features always come from surrogate_common."""
import numpy as np
import torch
from torch import nn

from surrogate_common import build_features, get_acc_base, get_acc_column, joint_vector


class DeflectionSurrogateMLP(nn.Module):
    """Small heteroscedastic MLP: features -> (mean, logvar) of the 3D base-frame residual [mm]."""

    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 3, p: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.mean = nn.Linear(hidden, out_dim)
        self.logvar = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.body(x)
        return self.mean(h), self.logvar(h).clamp(-6.0, 4.0)


def load_surrogate(ckpt_path: str, device: str = "cpu") -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    models = []
    for sd in ck["state_dicts"]:
        m = DeflectionSurrogateMLP(int(ck["in_dim"]), hidden=int(ck["hidden"])).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return dict(models=models, device=device, feature_set=ck["feature_set"],
                x_mean=np.asarray(ck["x_mean"], np.float32), x_std=np.asarray(ck["x_std"], np.float32),
                y_scale=float(ck["y_scale"]), holdout=list(ck.get("holdout", [])))


def predict_from_features(bundle: dict, feats: np.ndarray):
    """feats: (N, D) raw features. Returns mean, sigma in METERS, each (N, 3). Ensemble-aware."""
    x = (np.atleast_2d(feats).astype(np.float32) - bundle["x_mean"]) / (bundle["x_std"] + 1e-8)
    xt = torch.from_numpy(x).to(bundle["device"])
    means, vars_ = [], []
    with torch.no_grad():
        for m in bundle["models"]:
            mu, lv = m(xt)
            means.append(mu.cpu().numpy())
            vars_.append(np.exp(lv.cpu().numpy()))
    means, vars_ = np.stack(means), np.stack(vars_)
    mu = means.mean(0)
    var = (vars_ + means ** 2).mean(0) - mu ** 2          # aleatoric + epistemic (member spread)
    s = 1.0 / bundle["y_scale"]
    return mu.astype(np.float64) * s, np.sqrt(np.maximum(var, 1e-12)).astype(np.float64) * s


def predict_surrogate_acc(bundle: dict, measurement):
    """Returns delta_p_base [m] (3,) and sigma [m] (3,) for one measurement."""
    f = build_features(joint_vector(measurement), get_acc_base(measurement),
                       get_acc_column(measurement), measurement.joint_names, bundle["feature_set"])
    if f.shape[0] != bundle["x_mean"].shape[0]:
        raise ValueError(f"feature dim {f.shape[0]} != checkpoint {bundle['x_mean'].shape[0]}")
    mu, sig = predict_from_features(bundle, f[None])
    return mu[0], sig[0]
