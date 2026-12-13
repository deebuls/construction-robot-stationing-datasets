"""Train a deflection surrogate with robust loss functions and two-stage training.

Stage 1 (ep < mse_epochs): trains point prediction `mu` with MSE while freezing `lv` (log-variance).
Stage 2 (ep >= mse_epochs): unfreezes `lv` and trains both `mu` and uncertainty using the chosen loss:
  * gaussian-beta
  * student-t-fixed-mu
  * laplace
  * cauchy
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from surrogate_acc_bridge import DeflectionSurrogateMLP, load_surrogate, predict_from_features
from surrogate_common import FEATURE_SETS, build_features

Y_SCALE = 1e3  # train in millimetres for well-conditioned losses
LOSS_CHOICES = ("gaussian-beta", "student-t-fixed-mu", "laplace", "cauchy")


def normalize_loss_name(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    if key not in LOSS_CHOICES:
        raise ValueError(f"Unsupported loss '{name}'. Choose from {LOSS_CHOICES}.")
    return key


def make_X(d, feature_set):
    jn = [str(s) for s in d["joint_names"]]
    return np.stack([
        build_features(d["q"][i], d["a_base"][i], d["a_col"][i], jn, feature_set)
        for i in range(len(d["q"]))
    ])


def robust_loss(loss_name: str, mu: torch.Tensor, lv: torch.Tensor, y: torch.Tensor,
                df: float = 3.0, beta_a: float = 2.0, beta_b: float = 2.0) -> torch.Tensor:
    """Compute per-element mean loss given prediction `mu`, log-scale `lv`, and target `y`."""
    name = normalize_loss_name(loss_name)
    lv_clamped = torch.clamp(lv, min=-12.0, max=12.0)
    var = torch.exp(lv_clamped)
    scale = torch.exp(0.5 * lv_clamped)
    err = y - mu

    if name == "gaussian-beta":
        # Heteroscedastic Gaussian NLL + Beta-prior regularizer on normalized variance weight
        gauss_nll = 0.5 * (lv_clamped + (err ** 2) / var)
        w = torch.sigmoid(-lv_clamped)
        beta_pen = -((beta_a - 1.0) * torch.log(torch.clamp(w, min=1e-6)) +
                     (beta_b - 1.0) * torch.log(torch.clamp(1.0 - w, min=1e-6)))
        return (gauss_nll + 0.1 * beta_pen).mean()

    if name == "student-t-fixed-mu":
        # Student-t NLL with fixed degrees of freedom `df` and learned scale `scale = exp(0.5 * lv)`
        nu = float(df)
        z2 = (err / scale) ** 2
        log_norm = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi)
            - 0.5 * lv_clamped
        )
        t_nll = -log_norm + 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)
        return t_nll.mean()

    if name == "laplace":
        # Laplace NLL with scale `scale = exp(0.5 * lv)`
        lap_nll = math.log(2.0) + 0.5 * lv_clamped + torch.abs(err) / scale
        return lap_nll.mean()

    if name == "cauchy":
        # Cauchy NLL with scale `scale = exp(0.5 * lv)`
        cauchy_nll = math.log(math.pi) + 0.5 * lv_clamped + torch.log1p((err / scale) ** 2)
        return cauchy_nll.mean()

    raise ValueError(f"Unhandled loss '{name}'")


def set_uncertainty_trainable(model: DeflectionSurrogateMLP, trainable: bool) -> None:
    """Toggle gradients on uncertainty parameters (anything not in `mu` head)."""
    for name, param in model.named_parameters():
        if "mu" in name or "mean" in name:
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def rms3d(r):
    return float(np.sqrt((np.asarray(r) ** 2).sum(1).mean()))


def train_surrogate(
    npz_path,
    holdout,
    feature_set,
    out_path,
    loss_type="gaussian-beta",
    mse_epochs=100,
    df=3.0,
    val_frac=0.15,
    n_ensemble=3,
    epochs=400,
    patience=40,
    lr=2e-3,
    wd=1e-3,
    hidden=64,
    batch=128,
    seed=0,
    verbose=True,
):
    loss_type = normalize_loss_name(loss_type)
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
        best, best_sd, bad = np.inf, None, 0
        opt = None
        last_trainable_unc = None

        for ep in range(epochs):
            unc_stage = ep >= mse_epochs
            if unc_stage != last_trainable_unc:
                set_uncertainty_trainable(model, unc_stage)
                opt = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=lr,
                    weight_decay=wd,
                )
                if unc_stage:
                    # Reset early-stopping counter when entering joint mu + uncertainty stage
                    best, bad = np.inf, 0
                last_trainable_unc = unc_stage

            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                mu, lv = model(xtr[idx])
                if not unc_stage:
                    loss = F.mse_loss(mu, ytr[idx])
                else:
                    loss = robust_loss(loss_type, mu, lv, ytr[idx], df=df)
                opt.zero_grad()
                loss.backward()
                opt.step()

            if xva is not None and unc_stage:
                model.eval()
                with torch.no_grad():
                    v = robust_loss(loss_type, *model(xva), yva, df=df).item()
                if v < best - 1e-4:
                    best, bad = v, 0
                    best_sd = {kk: t.clone() for kk, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break

        final_sd = best_sd if best_sd is not None else {kk: t.clone() for kk, t in model.state_dict().items()}
        states.append(final_sd)
        if verbose:
            print(f"  member {k} [{loss_type}]: stopped at epoch {ep}, best val loss {best:.3f}")

    torch.save(
        dict(
            state_dicts=states,
            in_dim=X.shape[1],
            hidden=hidden,
            feature_set=feature_set,
            loss_type=loss_type,
            mse_epochs=mse_epochs,
            df=df,
            x_mean=x_mean,
            x_std=x_std,
            y_scale=Y_SCALE,
            holdout=list(holdout),
        ),
        out_path,
    )

    bundle = load_surrogate(out_path)

    def report(mask, tag):
        if not mask.any():
            return
        mu, _ = predict_from_features(bundle, X[mask])
        y = Y[mask] / Y_SCALE
        print(
            f"  [{tag:28s}] n={mask.sum():5d}  residual RMS rigid {1e3 * rms3d(y):5.2f} mm"
            f" -> after surrogate {1e3 * rms3d(y - mu):5.2f} mm"
        )

    if verbose:
        report(tr, "train")
        report(val, "held-out waypoints (val)")
        for h in holdout:
            report(ds == h, f"held-out dataset {h}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="surrogate_train_data.npz")
    ap.add_argument("--holdout", nargs="*", default=["pallet", "outdoor"])
    ap.add_argument("--feature-set", default="q_tilt", choices=FEATURE_SETS)
    ap.add_argument("--loss", default="gaussian-beta", choices=LOSS_CHOICES)
    ap.add_argument("--mse-epochs", type=int, default=100)
    ap.add_argument("--df", type=float, default=3.0)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out", default="surrogate_robust_ckpt.pt")
    a = ap.parse_args()
    train_surrogate(
        a.npz,
        a.holdout,
        a.feature_set,
        a.out,
        loss_type=a.loss,
        mse_epochs=a.mse_epochs,
        df=a.df,
        val_frac=a.val_frac,
        n_ensemble=a.ensemble,
        epochs=a.epochs,
    )