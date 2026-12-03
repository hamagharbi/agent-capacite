"""Donnees communes aux previsionnistes : series completees, normalisation, origines, cibles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import norm

from ..data.pipeline import Dataset


class ForecastData:
    def __init__(self, ds: Dataset, y_max: np.ndarray | None = None, y_mean: np.ndarray | None = None):
        """y_max et y_mean remplacent les series du jeu de donnees pour un scenario de decalage ;
        le bloc d'apprentissage est identique, donc la normalisation l'est aussi."""
        cfg = ds.cfg
        self.ds = ds
        self.L = cfg.window_hours
        self.H = cfg.horizon_hours
        self.levels = np.array(cfg.levels)
        y_max = ds.y_max if y_max is None else y_max
        y_mean = ds.y_mean if y_mean is None else y_mean
        self.y = ds.filled(y_max)                 # entrees completees [T, A]
        self.ym = ds.filled(y_mean)
        self.y_obs = y_max                        # cibles, NaN = non observe
        self.T, self.A = self.y.shape
        tr = ds.blocks.train
        self.mu = self.y[tr[0]:tr[1]].mean(axis=0)
        self.sd = self.y[tr[0]:tr[1]].std(axis=0) + 1e-6
        hours = ds.hours
        h = hours.hour.to_numpy()
        dow = hours.dayofweek.to_numpy()
        self.calendar = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                                  np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], axis=1)

    def origins(self, block: str) -> np.ndarray:
        """Origines t dont les cibles t+1..t+H tombent dans le bloc et dont la fenetre d'entree existe."""
        s, e = getattr(self.ds.blocks, block)
        return np.arange(max(s - 1, self.L - 1), e - self.H)

    def eval_origins(self) -> np.ndarray:
        """Toutes les origines de la validation a la fin du test (une prevision par heure)."""
        s = self.ds.blocks.val[0] - 1
        return np.arange(s, self.T - self.H)

    def targets(self, origins: np.ndarray) -> np.ndarray:
        """Cibles observees [origine, arc, horizon], NaN si non observees."""
        idx = origins[:, None] + np.arange(1, self.H + 1)[None, :]
        return np.transpose(self.y_obs[idx], (0, 2, 1))


def gaussian_quantiles(point: np.ndarray, sigma: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """point [O, A, H], sigma [A, H] -> quantiles [O, A, H, Q] tronques a zero."""
    z = norm.ppf(levels)
    q = point[..., None] + sigma[None, :, :, None] * z[None, None, None, :]
    return np.maximum(q, 0.0)


def residual_sigma(point: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Ecart type des residus par arc et horizon, calcule sur les cibles observees."""
    r = truth - point
    return np.sqrt(np.nanmean(r ** 2, axis=0)) + 1e-6


def save_forecast(path: Path, q: np.ndarray, origins: np.ndarray, levels: np.ndarray, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, q=q.astype(np.float32), origins=origins, levels=levels, **extra)


def load_forecast(path: Path) -> tuple[np.ndarray, np.ndarray]:
    f = np.load(path)
    return f["q"].astype(np.float64), f["origins"]
