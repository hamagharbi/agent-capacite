import numpy as np

from capagent.uncertainty import conformal

LEVELS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
Z = np.array([-1.645, -0.674, 0.0, 0.674, 1.645])


def _data(n, rng, scale=1.0):
    """Modele sous-dispersif : quantiles gaussiens d'ecart type 0.5, bruit d'ecart type `scale`.
    Charges centrees sur 20 : les bornes basses sont ecretees a 0, comme pour un debit reel."""
    y = rng.normal(20, scale, size=(n, 3, 2))
    q = np.broadcast_to(20 + Z * 0.5, (n, 3, 2, 5)).copy()
    return q, y


def test_conformal_quantile_rank():
    s = np.arange(1, 11, dtype=float)[:, None]
    assert conformal.conformal_quantile(s, 0.9)[0] == 10.0   # rang ceil(11 x 0.9) = 10
    assert conformal.conformal_quantile(s, 0.5)[0] == 6.0    # rang ceil(11 x 0.5) = 6


def test_cqr_restores_coverage():
    rng = np.random.default_rng(0)
    q_cal, y_cal = _data(2000, rng)
    q, y = _data(4000, rng)
    lo, hi = conformal.interval("raw", q_cal, y_cal, q, LEVELS, 0.9)
    raw_cov = np.mean((y >= lo) & (y <= hi))
    lo, hi = conformal.interval("cqr", q_cal, y_cal, q, LEVELS, 0.9)
    cqr_cov = np.mean((y >= lo) & (y <= hi))
    assert raw_cov < 0.7
    assert abs(cqr_cov - 0.9) < 0.02


def test_upper_bound_cqr():
    rng = np.random.default_rng(1)
    q_cal, y_cal = _data(2000, rng)
    q, y = _data(4000, rng)
    U = conformal.upper_bound("cqr", q_cal, y_cal, q, LEVELS, 0.95)
    assert abs(np.mean(y <= U) - 0.95) < 0.015


def test_aci_tracks_shift():
    """Apres un doublement du bruit, ACI revient pres de la cible alors que CQR fige decroche."""
    rng = np.random.default_rng(2)
    q_cal, y_cal = _data(500, rng)
    q, y = _data(3000, rng, scale=2.0)
    U_static = conformal.upper_bound("cqr", q_cal, y_cal, q, LEVELS, 0.9)
    U_aci = conformal.run_aci("upper", q_cal, y_cal, q, y, LEVELS, 0.9, gamma=0.01)
    tail = slice(1500, None)
    assert np.mean(y[tail] <= U_static[tail]) < 0.8
    assert abs(np.mean(y[tail] <= U_aci[tail]) - 0.9) < 0.04


def test_peak_aci_covers_cycle_peak():
    """La borne de pointe couvre le maximum du cycle au niveau vise, avec un retour differe de 24 h."""
    rng = np.random.default_rng(3)
    O, A, H = 1500, 3, 24
    y = rng.gamma(2.0, 5.0, size=(O, A, H))
    q = np.broadcast_to(np.array([2.0, 5.0, 8.0, 12.0, 20.0]), (O, A, H, 5)).copy()
    s = conformal.peak_scores(q, y, 4)
    assert s.shape == (O, A)
    Q = conformal.run_aci_peak(s[:500], s[500:], 0.05, 0.01, delay=H)
    covered = s[500:] <= Q
    assert abs(covered[300:].mean() - 0.95) < 0.03
