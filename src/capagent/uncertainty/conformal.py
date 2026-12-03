"""Calibration conforme : par decoupage (split), regression quantile conformalisee (CQR) et
calibration adaptative en ligne (ACI). Tous les calculs sont faits par arc et par horizon.

Notations : q [origine, arc, horizon, niveau] quantiles bruts ; y [origine, arc, horizon] cibles
(NaN si non observees).
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, level) -> np.ndarray:
    """Le ceil((n+1) level)-ieme plus petit score le long de l'axe 0 (NaN ignores).

    `level` est un scalaire ou un tableau de la forme scores.shape[1:]. Si ce rang depasse n,
    le plus grand score est retenu (borne finie, au lieu d'un intervalle infini).
    """
    s = np.sort(scores, axis=0)                       # les NaN vont a la fin
    n = np.sum(~np.isnan(scores), axis=0)
    rank = np.ceil((n + 1) * np.asarray(level)) - 1
    idx = np.clip(rank, 0, np.maximum(n - 1, 0)).astype(int)
    out = np.take_along_axis(s, idx[None, ...], axis=0)[0]
    return np.where(n > 0, out, 0.0)


def _level_index(levels: np.ndarray, tau: float) -> int:
    return int(np.argmin(np.abs(levels - tau)))


def interval(method: str, q_cal: np.ndarray, y_cal: np.ndarray, q: np.ndarray, levels: np.ndarray,
             coverage: float) -> tuple[np.ndarray, np.ndarray]:
    """Intervalle central de couverture nominale `coverage` (0.5 ou 0.9), methode statique.

    raw   : quantiles bruts du modele ;
    split : mediane +/- quantile conforme des residus absolus ;
    cqr   : quantiles bruts elargis du quantile conforme du score max(q_lo - y, y - q_hi).
    """
    lo_i = _level_index(levels, (1 - coverage) / 2)
    hi_i = _level_index(levels, (1 + coverage) / 2)
    med_i = _level_index(levels, 0.5)
    if method == "raw":
        return q[..., lo_i], q[..., hi_i]
    if method == "split":
        Q = conformal_quantile(np.abs(y_cal - q_cal[..., med_i]), coverage)
        return np.maximum(q[..., med_i] - Q, 0), q[..., med_i] + Q
    if method == "cqr":
        s = np.maximum(q_cal[..., lo_i] - y_cal, y_cal - q_cal[..., hi_i])
        Q = conformal_quantile(s, coverage)
        return np.maximum(q[..., lo_i] - Q, 0), q[..., hi_i] + Q
    raise ValueError(method)


def upper_bound(method: str, q_cal: np.ndarray, y_cal: np.ndarray, q: np.ndarray, levels: np.ndarray,
                u: float) -> np.ndarray:
    """Borne superieure unilaterale de niveau u (P(y <= borne) visee = u), methode statique."""
    base_i = _level_index(levels, u)
    if method == "raw":
        return q[..., base_i]
    if method == "split":
        med_i = _level_index(levels, 0.5)
        Q = conformal_quantile(y_cal - q_cal[..., med_i], u)
        return np.maximum(q[..., med_i] + Q, 0)
    if method == "cqr":
        Q = conformal_quantile(y_cal - q_cal[..., base_i], u)
        return np.maximum(q[..., base_i] + Q, 0)
    raise ValueError(method)


class AdaptiveConformal:
    """ACI (Gibbs et Candes, 2021) sur un score conforme, avec retour d'information differe.

    Pour chaque arc et chaque horizon, le niveau alpha_t est mis a jour quand la cible de l'origine
    o a l'horizon h devient connue, c'est-a-dire a l'heure o + h :
        alpha <- alpha + gamma (alpha_cible - err),   err = 1{score > correction appliquee}.
    Les scores observes rejoignent la reserve de scores, une fenetre glissante de taille fixe.
    """

    def __init__(self, cal_scores: np.ndarray, target_alpha: float, gamma: float, window: int | None = None):
        self.alpha_target = target_alpha
        self.gamma = gamma
        self.window = window or cal_scores.shape[0]
        self.buffer = list(cal_scores[-self.window:])
        self.alpha_t = np.full(cal_scores.shape[1:], target_alpha)

    def current_Q(self) -> np.ndarray:
        scores = np.stack(self.buffer[-self.window:])
        return conformal_quantile(scores, np.clip(1 - self.alpha_t, 0.0, 1.0))

    def update(self, scores: np.ndarray, known: np.ndarray, Q_used: np.ndarray) -> None:
        upd = known & ~np.isnan(scores)
        err = (scores > Q_used).astype(float)
        self.alpha_t = np.where(upd, self.alpha_t + self.gamma * (self.alpha_target - err), self.alpha_t)
        self.buffer.append(np.where(upd, scores, np.nan))
        if len(self.buffer) > 2 * self.window:
            self.buffer = self.buffer[-self.window:]


def peak_scores(q: np.ndarray, y: np.ndarray, level_idx: int) -> np.ndarray:
    """Score de la pointe du cycle : max_h y - max_h q^(u), de forme [O, A] (NaN si aucune cible connue)."""
    with np.errstate(all="ignore"):
        known = np.any(~np.isnan(y), axis=-1)
        peak = np.where(known, np.nanmax(np.where(np.isnan(y), -np.inf, y), axis=-1), np.nan)
    return peak - np.max(q[..., level_idx], axis=-1)


def run_aci_peak(s_cal: np.ndarray, s: np.ndarray, alpha: float, gamma: float, delay: int) -> np.ndarray:
    """ACI sur le score de pointe, une origine par heure. Le score de l'origine o n'est connu qu'apres
    la fin de son cycle, soit `delay` heures plus tard. Retourne la correction Q [O, A]."""
    aci = AdaptiveConformal(s_cal, alpha, gamma)
    O, A = s.shape
    Qs = np.zeros((O, A))
    known = np.ones(A, dtype=bool)
    for o in range(O):
        src = o - delay
        if src >= 0:
            aci.update(s[src], known, Qs[src])
        Qs[o] = aci.current_Q()
    return Qs


def score_fn(kind: str, levels: np.ndarray, nominal: float):
    if kind == "interval":
        lo_i = _level_index(levels, (1 - nominal) / 2)
        hi_i = _level_index(levels, (1 + nominal) / 2)
        return lambda qq, yy: np.maximum(qq[..., lo_i] - yy, yy - qq[..., hi_i]), lo_i, hi_i
    hi_i = _level_index(levels, nominal)
    return lambda qq, yy: yy - qq[..., hi_i], None, hi_i


def run_aci(kind: str, q_cal: np.ndarray, y_cal: np.ndarray, q: np.ndarray, y: np.ndarray,
            levels: np.ndarray, nominal: float, gamma: float):
    """Execute ACI en ligne sur des origines consecutives (une par heure).

    kind = "interval" : intervalle central de couverture `nominal`, score CQR ;
    kind = "upper"    : borne unilaterale de niveau `nominal`, score y - q_base.
    Retourne (bas, haut) pour "interval" et la borne pour "upper", de forme [O, A, H].
    """
    O, A, H = y.shape
    score, lo_i, hi_i = score_fn(kind, levels, nominal)
    aci = AdaptiveConformal(score(q_cal, y_cal), 1 - nominal, gamma)
    Qs = np.zeros((O, A, H))
    all_scores = score(q, y)
    hs = np.arange(1, H + 1)
    for o in range(O):
        src = o - hs                                         # origine dont la cible h arrive maintenant
        ok = src >= 0
        if ok.any():
            new = np.full((A, H), np.nan)
            Qu = np.zeros((A, H))
            new[:, ok] = all_scores[src[ok], :, hs[ok] - 1].T
            Qu[:, ok] = Qs[src[ok], :, hs[ok] - 1].T
            known = np.broadcast_to(ok[None, :], (A, H))
            aci.update(new, known, Qu)
        Qs[o] = aci.current_Q()
    if kind == "interval":
        return np.maximum(q[..., lo_i] - Qs, 0), q[..., hi_i] + Qs
    return np.maximum(q[..., hi_i] + Qs, 0)
