"""Previsionnistes par lien classiques : naif saisonnier, Holt-Winters (ETS) et SARIMA.

Chacun produit une prevision ponctuelle ; les quantiles sont gaussiens, avec un ecart type par arc
et par horizon estime sur les residus du bloc de validation.
"""
from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .base import ForecastData, gaussian_quantiles, residual_sigma

M = 24  # periode saisonniere en heures


class _PointForecaster:
    name = "base"

    def __init__(self, fd: ForecastData):
        self.fd = fd
        self.sigma = None

    def point(self, origins: np.ndarray) -> np.ndarray:  # [O, A, H]
        raise NotImplementedError

    def fit(self, seed: int = 0) -> None:
        val = self.fd.origins("val")
        self.sigma = residual_sigma(self.point(val), self.fd.targets(val))

    def predict(self, origins: np.ndarray) -> np.ndarray:
        return gaussian_quantiles(self.point(origins), self.sigma, self.fd.levels)


class SeasonalNaive(_PointForecaster):
    """y_{t+h} = y_{t+h-24} pour h <= 24."""

    name = "naive"

    def point(self, origins):
        h = np.arange(1, self.fd.H + 1)
        idx = origins[:, None] + h[None, :] - M * np.ceil(h / M).astype(int)[None, :]
        return np.transpose(self.fd.y[idx], (0, 2, 1))


class HoltWinters(_PointForecaster):
    """Lissage exponentiel a saisonnalite additive de 24 h, parametres estimes sur l'apprentissage.

    Les parametres restent fixes ; les etats (niveau, saisons) sont mis a jour a chaque heure par la
    recursion, ce qui donne une prevision a chaque origine sans re-estimation.
    """

    name = "ets"

    def fit(self, seed: int = 0) -> None:
        tr = self.fd.ds.blocks.train
        y = self.fd.y
        T, A = y.shape
        self.level = np.zeros((T, A))
        self.season = np.zeros((T, A))
        for a in range(A):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ExponentialSmoothing(y[tr[0]:tr[1], a], seasonal="add", seasonal_periods=M,
                                           initialization_method="estimated").fit()
            alpha = res.params["smoothing_level"]
            gamma = res.params["smoothing_seasonal"]
            lev = res.params["initial_level"]
            seas = list(res.params["initial_seasons"])
            for t in range(T):
                s_old = seas[-M]
                new_lev = alpha * (y[t, a] - s_old) + (1 - alpha) * lev
                new_seas = gamma * (y[t, a] - lev) + (1 - gamma) * s_old
                lev = new_lev
                seas.append(new_seas)
                self.level[t, a] = lev
                self.season[t, a] = new_seas
        super().fit(seed)

    def point(self, origins):
        h = np.arange(1, self.fd.H + 1)
        sidx = origins[:, None] + h[None, :] - M * np.ceil(h / M).astype(int)[None, :]
        lev = self.level[origins][:, None, :]                    # [O, 1, A]
        out = lev + self.season[sidx]                            # [O, H, A]
        return np.maximum(np.transpose(out, (0, 2, 1)), 0.0)


class Sarima(_PointForecaster):
    """SARIMA(p,0,0)(0,1,0)_24 avec constante : AR(p) sur la serie differenciee saisonnierement,
    estime par moindres carres sur l'apprentissage. L'ordre p est choisi sur la validation."""

    name = "sarima"
    orders = (1, 2, 3, 6, 12, 24)

    def _fit_order(self, p: int) -> np.ndarray:
        tr = self.fd.ds.blocks.train
        y = self.fd.y
        z = y[M:] - y[:-M]                                       # z[t-M] = y[t] - y[t-M]
        coefs = []
        lo, hi = max(tr[0], M + p), tr[1]
        for a in range(self.fd.A):
            target = z[lo - M:hi - M, a]
            X = np.column_stack([np.ones(hi - lo)] + [z[lo - M - i:hi - M - i, a] for i in range(1, p + 1)])
            coefs.append(np.linalg.lstsq(X, target, rcond=None)[0])
        return np.array(coefs)                                   # [A, p+1]

    def _point(self, origins, coefs):
        y = self.fd.y
        p = coefs.shape[1] - 1
        O, A, H = len(origins), self.fd.A, self.fd.H
        # z observes jusqu'a t : z_s = y_s - y_{s-M}
        hist = np.stack([y[origins - i] - y[origins - i - M] for i in range(p)], axis=1)  # [O, p, A]
        buf = list(np.transpose(hist, (1, 0, 2))[::-1])          # du plus ancien au plus recent
        out = np.zeros((O, H, A))
        for h in range(1, H + 1):
            zhat = coefs[:, 0][None, :] + sum(coefs[:, i][None, :] * buf[-i] for i in range(1, p + 1))
            buf.append(zhat)
            out[:, h - 1, :] = zhat + y[origins + h - M]
        return np.maximum(np.transpose(out, (0, 2, 1)), 0.0)

    def fit(self, seed: int = 0) -> None:
        val = self.fd.origins("val")
        truth = self.fd.targets(val)
        best = None
        for p in self.orders:
            coefs = self._fit_order(p)
            pred = self._point(val, coefs)
            rmse = np.mean([np.sqrt(np.nanmean((truth[:, :, h - 1] - pred[:, :, h - 1]) ** 2))
                            for h in self.fd.ds.cfg.report_horizons])
            if best is None or rmse < best[0]:
                best = (rmse, p, coefs)
        self.order, self.coefs = best[1], best[2]
        super().fit(seed)

    def point(self, origins):
        return self._point(origins, self.coefs)
