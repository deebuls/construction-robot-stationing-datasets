"""Train the deflection surrogate.

Splits:
  * --holdout        : whole datasets excluded from training (leave-one-dataset-out)
  * --val-frac       : fraction of *waypoints* (all datasets) excluded from training and used for
                       early stopping + a held-out-waypoint report. Waypoints are identical across
                       datasets, so a random per-row split would leak.
Feature sets (see surrogate_common.py): q | q_phys | q_tilt | q_rawacc.
Run the ablation q vs q_phys vs q_tilt: if q matches q_tilt, the accelerometers add nothing.
"""
import argparse

import numpy as np
import torch

from surrogate_acc_bridge import DeflectionSurrogateMLP, load_surrogate, predict_from_features
from surrogate_common import FEATURE_SETS, build_features

Y_SCALE = 1e3  # train in millimetres for well-conditioned losses


def make_X(d, feature_set):
    jn = [str(s) for s in d["joint_names"]]
    return np.stack([build_features(d["q"][i], d["a_base"][i], d["a_col"][i], jn, feature_set)
                     for i in range(len(d["q"]))])


def nll(mu, lv, y):
    return (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()


def rms3d(r):
    return float(np.sqrt((np.asarray(r) ** 2).sum(1).mean()))


def train_surrogate(npz_path, holdout, feature_set, out_path, val_frac=0.15, n_ensemble=3,
                    epochs=400, patience=40, lr=2e-3, wd=1e-3, hidden=64, batch=128, seed=0, verbose=True):
    d = dict(np.load(npz_path, allow_pickle=False))
    X, Y = make_X(d, feature_set), d["y"].astype(np.float32) * Y_SCALE
    ds, wp = d["dataset"], d["waypoint"]

    train_pool = ~np.isin(ds, list(holdout))
    rng = np.random.default_rng(seed)
    wps = np.unique(wp[train_pool])
    val_wps = rng.choice(wps, int(val_frac * len(wps)), replace=False) if val_frac > 0 else np.array([], int)
    val = train_pool & np.isin(wp, val_wps)
    tr = train_pool & ~val

    x_mean, x_std = X[tr].mean(0), X[tr].std(0)
    norm = lambda a: torch.from_numpy(((a - x_mean) / (x_std + 1e-8)).astype(np.float32))
    xtr, ytr = norm(X[tr]), torch.from_numpy(Y[tr])
    xva, yva = (norm(X[val]), torch.from_numpy(Y[val])) if val.any() else (None, None)

    states = []
    for k in range(n_ensemble):
        torch.manual_seed(seed + k)
        model = DeflectionSurrogateMLP(X.shape[1], hidden=hidden)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        best, best_sd, bad = np.inf, None, 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                mu, lv = model(xtr[idx])
                loss = nll(mu, lv, ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            if xva is not None:
                model.eval()
                with torch.no_grad():
                    v = nll(*model(xva), yva).item()
                if v < best - 1e-4:
                    best, bad = v, 0
                    best_sd = {kk: t.clone() for kk, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
        states.append(best_sd if best_sd is not None else model.state_dict())
        if verbose:
            print(f"  member {k}: stopped at epoch {ep}, best val NLL {best:.3f}")

    torch.save(dict(state_dicts=states, in_dim=X.shape[1], hidden=hidden, feature_set=feature_set,
                    x_mean=x_mean, x_std=x_std, y_scale=Y_SCALE, holdout=list(holdout)), out_path)

    # ---- label-space report (NOT the end metric -- use run_surrogate_acc_eval.py for that)
    bundle = load_surrogate(out_path)
    def report(mask, tag):
        if not mask.any():
            return
        mu, _ = predict_from_features(bundle, X[mask])
        y = Y[mask] / Y_SCALE
        print(f"  [{tag:28s}] n={mask.sum():5d}  residual RMS rigid {1e3*rms3d(y):5.2f} mm"
              f" -> after surrogate {1e3*rms3d(y - mu):5.2f} mm")
    if verbose:
        report(tr, "train")
        report(val, "held-out waypoints (val)")
        for h in holdout:
            report(ds == h, f"held-out dataset {h}")
    return out_path, 1e3*rms3d(y - mu)
    if verbose:


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="surrogate_train_data.npz")
    ap.add_argument("--holdout", nargs="*", default=["pallet", "outdoor"])
    ap.add_argument("--feature-set", default="q_tilt", choices=FEATURE_SETS)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out", default="surrogate_acc_ckpt.pt")
    a = ap.parse_args()
    train_surrogate(a.npz, a.holdout, a.feature_set, a.out, a.val_frac, a.ensemble, a.epochs)

