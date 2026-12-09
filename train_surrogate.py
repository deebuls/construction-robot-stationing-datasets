import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split


class DeflectionSurrogateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.head_mean = nn.Linear(hidden_dim // 2, 3)
        self.head_logvar = nn.Linear(hidden_dim // 2, 3)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        mean = self.head_mean(h)
        # Clamp log-variance to keep std roughly within ~0.3 mm to ~100 mm
        logvar = torch.clamp(self.head_logvar(h), min=-11.5, max=-2.0)
        return mean, logvar


def gaussian_nll(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor):
    inv_var = torch.exp(-logvar)
    return 0.5 * torch.mean(inv_var * (target - mean) ** 2 + logvar)


if __name__ == "__main__":
    data = np.load("surrogate_train_data.npz")
    X, Y = data["X"], data["Y"]

    # Standardize inputs for stable training
    x_mean, x_std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X_norm = (X - x_mean) / x_std

    ds = TensorDataset(torch.from_numpy(X_norm), torch.from_numpy(Y))
    n_val = max(1, int(0.15 * len(ds)))
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = DeflectionSurrogateMLP(in_dim=X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, 151):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            mean, logvar = model(bx)
            loss = gaussian_nll(mean, logvar, by)
            loss.backward()
            opt.step()

        if epoch % 30 == 0:
            model.eval()
            val_err_mm = []
            with torch.no_grad():
                for bx, by in val_loader:
                    mean, _ = model(bx)
                    err = np.linalg.norm((mean - by).numpy()[:, :2] * 1e3, axis=1)
                    val_err_mm.append(err)
            r95 = np.percentile(np.concatenate(val_err_mm), 95)
            print(f"Epoch {epoch:3d} | Val XY R95: {r95:.2f} mm")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": X.shape[1],
            "x_mean": x_mean,
            "x_std": x_std,
        },
        "surrogate_ckpt.pt",
    )
