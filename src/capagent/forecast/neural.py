"""Previsionnistes neuronaux multi-quantiles : LSTM a poids partages (par lien) et DCRNN (graphe).

Les deux modeles recoivent la meme fenetre de L heures (charge maximale et moyenne normalisees,
variables calendaires) et predisent 24 horizons x 5 quantiles, appris avec la perte pinball.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .base import ForecastData


def pinball(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """pred [..., Q], target et mask [...] ; moyenne sur les cibles observees."""
    diff = target.unsqueeze(-1) - pred
    loss = torch.maximum(levels * diff, (levels - 1) * diff)
    m = mask.unsqueeze(-1).float()
    return (loss * m).sum() / (m.sum() * len(levels)).clamp(min=1.0)


class SharedLSTM(nn.Module):
    """Un seul LSTM applique a chaque arc separement : il ne voit que l'historique de l'arc predit."""

    def __init__(self, n_feat: int, hidden: int, H: int, Q: int):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, H * Q)
        self.H, self.Q = H, Q

    def forward(self, x):                      # x [B, L, A, F]
        B, L, A, F = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(B * A, L, F)
        _, (h, _) = self.lstm(seq)
        return self.head(h[-1]).view(B, A, self.H, self.Q)


class DiffusionConv(nn.Module):
    """Convolution de diffusion a K pas dans les deux sens du graphe (Li et al., 2018)."""

    def __init__(self, supports: list[torch.Tensor], k: int, c_in: int, c_out: int):
        super().__init__()
        self.supports = supports
        self.k = k
        self.lin = nn.Linear(c_in * (1 + len(supports) * k), c_out)

    def forward(self, x):                      # x [B, A, C]
        outs = [x]
        for S in self.supports:
            xk = x
            for _ in range(self.k):
                xk = torch.einsum("ij,bjc->bic", S, xk)
                outs.append(xk)
        return self.lin(torch.cat(outs, dim=-1))


class DCGRUCell(nn.Module):
    def __init__(self, supports, k, c_in, hidden):
        super().__init__()
        self.gates = DiffusionConv(supports, k, c_in + hidden, 2 * hidden)
        self.cand = DiffusionConv(supports, k, c_in + hidden, hidden)
        self.hidden = hidden

    def forward(self, x, h):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], -1))).chunk(2, dim=-1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1)))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    """Encodeur DCGRU a deux couches et tete multi-horizon, multi-quantile, partagee entre arcs."""

    def __init__(self, supports, k: int, n_feat: int, hidden: int, H: int, Q: int):
        super().__init__()
        self.cells = nn.ModuleList([DCGRUCell(supports, k, n_feat, hidden),
                                    DCGRUCell(supports, k, hidden, hidden)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, H * Q))
        self.hidden, self.H, self.Q = hidden, H, Q

    def forward(self, x):                      # x [B, L, A, F]
        B, L, A, _ = x.shape
        hs = [x.new_zeros(B, A, self.hidden) for _ in self.cells]
        for t in range(L):
            inp = x[:, t]
            for i, cell in enumerate(self.cells):
                hs[i] = cell(inp, hs[i])
                inp = hs[i]
        return self.head(hs[-1]).view(B, A, self.H, self.Q)


def random_walk_supports(W: np.ndarray, device) -> list[torch.Tensor]:
    """Matrices de transition avant D_out^-1 W et arriere D_in^-1 W^T."""
    fwd = W / W.sum(axis=1, keepdims=True).clip(min=1e-9)
    bwd = W.T / W.T.sum(axis=1, keepdims=True).clip(min=1e-9)
    return [torch.tensor(fwd, dtype=torch.float32, device=device),
            torch.tensor(bwd, dtype=torch.float32, device=device)]


class NeuralForecaster:
    """Entrainement, arret precoce sur la validation et inference pour les deux architectures."""

    def __init__(self, fd: ForecastData, kind: str, use_graph: bool = True, use_calendar: bool = True,
                 device: str | None = None):
        self.fd, self.kind = fd, kind
        self.use_graph, self.use_calendar = use_graph, use_calendar
        self.name = kind if (use_graph and use_calendar) else f"{kind}_{'nograph' if not use_graph else 'nocal'}"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = fd.ds.cfg
        self.cfg = cfg
        dev = self.device
        self.Y = torch.tensor((fd.y - fd.mu) / fd.sd, dtype=torch.float32, device=dev)
        self.YM = torch.tensor((fd.ym - fd.mu) / fd.sd, dtype=torch.float32, device=dev)
        self.CAL = torch.tensor(fd.calendar, dtype=torch.float32, device=dev)
        obs = np.nan_to_num((fd.y_obs - fd.mu) / fd.sd, nan=0.0)
        self.T_obs = torch.tensor(obs, dtype=torch.float32, device=dev)
        self.M_obs = torch.tensor(~np.isnan(fd.y_obs), dtype=torch.bool, device=dev)
        self.levels_t = torch.tensor(fd.levels, dtype=torch.float32, device=dev)
        self.n_feat = 2 + (4 if use_calendar else 0)
        self.train_time_s = None
        self.epochs_run = None

    def _build(self) -> nn.Module:
        H, Q = self.fd.H, len(self.fd.levels)
        if self.kind == "lstm":
            return SharedLSTM(self.n_feat, self.cfg.hidden, H, Q)
        W = self.fd.ds.topo.line_graph_adjacency() if self.use_graph else np.eye(self.fd.A)
        sup = random_walk_supports(W, self.device)
        return DCRNN(sup, self.cfg.diffusion_k, self.n_feat, self.cfg.dcrnn_hidden, H, Q)

    def _batch(self, origins: torch.Tensor):
        L, H = self.fd.L, self.fd.H
        win = origins[:, None] - torch.arange(L - 1, -1, -1, device=self.device)[None, :]     # [B, L]
        x = torch.stack([self.Y[win], self.YM[win]], dim=-1)                                   # [B, L, A, 2]
        if self.use_calendar:
            cal = self.CAL[win].unsqueeze(2).expand(-1, -1, self.fd.A, -1)
            x = torch.cat([x, cal], dim=-1)
        tgt = origins[:, None] + torch.arange(1, H + 1, device=self.device)[None, :]          # [B, H]
        y = self.T_obs[tgt].permute(0, 2, 1)                                                   # [B, A, H]
        m = self.M_obs[tgt].permute(0, 2, 1)
        return x, y, m

    def _eval_loss(self, model, origins: np.ndarray) -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(origins), 64):
                o = torch.tensor(origins[i:i + 64], device=self.device)
                x, y, m = self._batch(o)
                tot += pinball(model(x), y, m, self.levels_t).item() * len(o)
                n += len(o)
        return tot / max(n, 1)

    def fit(self, seed: int = 0) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = self._build().to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr)
        train = self.fd.origins("train")
        train = train[self.fd.ds.mask[train + 1].any(axis=1)]   # au moins une cible observee
        val = self.fd.origins("val")
        best, best_state, wait = np.inf, None, 0
        t0 = time.perf_counter()
        for epoch in range(self.cfg.epochs):
            model.train()
            order = rng.permutation(train)
            for i in range(0, len(order), self.cfg.batch_size):
                o = torch.tensor(order[i:i + self.cfg.batch_size], device=self.device)
                x, y, m = self._batch(o)
                loss = pinball(model(x), y, m, self.levels_t)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            v = self._eval_loss(model, val)
            if v < best - 1e-4:
                best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= self.cfg.patience:
                    break
        model.load_state_dict(best_state)
        self.model = model
        self.val_loss = best
        self.epochs_run = epoch + 1
        self.train_time_s = time.perf_counter() - t0
        self.n_params = sum(p.numel() for p in model.parameters())

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "val_loss": self.val_loss, "epochs": self.epochs_run,
                    "train_time_s": self.train_time_s, "n_params": self.n_params}, path)

    def load(self, path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model = self._build().to(self.device)
        self.model.load_state_dict(ckpt["state"])
        self.val_loss, self.epochs_run = ckpt["val_loss"], ckpt["epochs"]
        self.train_time_s, self.n_params = ckpt["train_time_s"], ckpt["n_params"]

    def predict(self, origins: np.ndarray) -> np.ndarray:
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(origins), 64):
                o = torch.tensor(origins[i:i + 64], device=self.device)
                x, _, _ = self._batch(o)
                out.append(self.model(x).cpu().numpy())
        q = np.concatenate(out)                                  # [O, A, H, Q] normalise
        q = q * self.fd.sd[None, :, None, None] + self.fd.mu[None, :, None, None]
        return np.maximum(np.sort(q, axis=-1), 0.0)
