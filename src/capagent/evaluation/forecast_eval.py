"""Evaluation des previsions (RMSE, MAPE, pinball par horizon) et des methodes de calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agent import experiments
from ..config import Config
from ..data import pipeline, scenarios
from ..forecast.base import ForecastData
from ..uncertainty import conformal
from .stats import mean_ci

METHODS = ("raw", "split", "cqr", "aci")


def point_metrics(q: np.ndarray, y: np.ndarray, levels: np.ndarray, mu: np.ndarray, h: int) -> dict:
    med = conformal._level_index(levels, 0.5)
    yy, pp = y[:, :, h - 1], q[:, :, h - 1, med]
    ok = ~np.isnan(yy)
    err = yy - pp
    rmse = float(np.sqrt(np.mean(err[ok] ** 2)))
    # MAPE sur les points dont la charge depasse 5 % de la moyenne de l'arc (evite les divisions par ~0)
    big = ok & (yy > 0.05 * mu[None, :])
    mape = float(np.mean(np.abs(err[big]) / yy[big]) * 100)
    d = yy[..., None] - q[:, :, h - 1, :]
    pin = np.maximum(levels * d, (levels - 1) * d)
    pinball = float(np.mean(pin[ok]))
    return {"rmse": rmse, "mape": mape, "pinball": pinball}


def _split(fd: ForecastData, origins: np.ndarray):
    pos = {int(o): i for i, o in enumerate(origins)}
    cal = np.array([pos[o] for o in fd.origins("calib")])
    test = np.array([pos[o] for o in fd.origins("test")])
    return cal, test


def calibration_rows(model: str, seed: int, scenario: str, q, y, cal, test, levels, gamma) -> list[dict]:
    rows = []
    for nominal in (0.5, 0.9):
        for method in METHODS:
            if method == "aci":
                lo, hi = conformal.run_aci("interval", q[cal], y[cal], q[test[0]:], y[test[0]:], levels,
                                           nominal, gamma)
                lo, hi = lo[: len(test)], hi[: len(test)]
            else:
                lo, hi = conformal.interval(method, q[cal], y[cal], q[test], levels, nominal)
            yt = y[test]
            ok = ~np.isnan(yt)
            cov = float(np.mean(((yt >= lo) & (yt <= hi))[ok]))
            width = float(np.mean((hi - lo)[ok]))
            rows.append({"model": model, "seed": seed, "scenario": scenario, "kind": "interval",
                         "method": method, "nominal": nominal, "coverage": cov, "width": width})
    for u in (0.75, 0.9, 0.95, 0.99):
        for method in ("raw", "cqr", "aci"):
            if method == "raw" and u not in levels:
                continue
            if method == "aci":
                U = conformal.run_aci("upper", q[cal], y[cal], q[test[0]:], y[test[0]:], levels, u, gamma)[: len(test)]
            else:
                U = conformal.upper_bound(method, q[cal], y[cal], q[test], levels, u)
            yt = y[test]
            ok = ~np.isnan(yt)
            rows.append({"model": model, "seed": seed, "scenario": scenario, "kind": "upper",
                         "method": method, "nominal": u, "coverage": float(np.mean((yt <= U)[ok])),
                         "width": float(np.mean((U - q[test][..., conformal._level_index(levels, 0.5)])[ok]))})
    rows += peak_rows(model, seed, scenario, q, y, cal, test, levels, gamma)
    return rows


def peak_rows(model, seed, scenario, q, y, cal, test, levels, gamma, u=0.95) -> list[dict]:
    """Couverture de la pointe du cycle (max_h y <= max_h U), la grandeur que le planificateur dimensionne."""
    ui = conformal._level_index(levels, u)
    s_cal = conformal.peak_scores(q[cal], y[cal], ui)
    s = conformal.peak_scores(q[test[0]:], y[test[0]:], ui)
    Q0 = conformal.conformal_quantile(s_cal, u)
    corr = {
        "raw": np.zeros_like(s),
        "cqr": np.broadcast_to(Q0, s.shape),
        "aci": conformal.run_aci_peak(s_cal, s, 1 - u, gamma, delay=y.shape[2]),
    }
    U_h = conformal.upper_bound("cqr", q[cal], y[cal], q[test[0]:], levels, u)
    peak_q = np.max(q[test[0]:][..., ui], axis=-1)
    corr["hourly"] = np.max(U_h, axis=-1) - peak_q
    rows = []
    for method, Q in corr.items():
        Q, ss = Q[: len(test)], s[: len(test)]
        ok = ~np.isnan(ss)
        rows.append({"model": model, "seed": seed, "scenario": scenario, "kind": "peak", "method": method,
                     "nominal": u, "coverage": float(np.mean((ss <= Q)[ok])),
                     "width": float(np.mean((peak_q[: len(test)] + Q)[ok]))})
    return rows


def run(cfg: Config, shift_models=("dcrnn",), shift_scenarios=("spike", "failure", "matrix")) -> None:
    ds = pipeline.load(cfg)
    fd = ForecastData(ds)
    out = cfg.results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    levels = fd.levels
    metric_rows, calib_rows = [], []
    for model in experiments.ALL_MODELS:
        for seed in experiments.model_seeds(cfg, model):
            path = experiments.forecast_path(cfg, "nominal", model, seed)
            if not path.exists():
                continue
            q, origins = experiments.scenario_forecast(ds, scenarios.build(ds, "nominal"), model, seed)
            y = fd.targets(origins)
            cal, test = _split(fd, origins)
            for h in cfg.report_horizons:
                metric_rows.append({"model": model, "seed": seed, "horizon": h,
                                    **point_metrics(q[test], y[test], levels, fd.mu, h)})
            calib_rows += calibration_rows(model, seed, "nominal", q, y, cal, test, levels, cfg.aci_gamma)
            print(f"[evaluate] {cfg.dataset} {model} graine {seed}", flush=True)
    # Calibration sous decalage : previsions du modele entraine, rejouees sur les series du scenario
    for name in shift_scenarios:
        sc = scenarios.build(ds, name)
        y_s, ym_s = scenarios.natural_loads(ds, sc)
        fd_s = ForecastData(ds, y_s, ym_s)
        for model in shift_models:
            for seed in experiments.model_seeds(cfg, model):
                if not experiments.model_path(cfg, model, seed).exists() and experiments.is_stochastic(model):
                    continue
                q, origins = experiments.scenario_forecast(ds, sc, model, seed, fd_s)
                y = fd_s.targets(origins)
                cal, test = _split(fd_s, origins)
                calib_rows += [r for r in calibration_rows(model, seed, name, q, y, cal, test, levels, cfg.aci_gamma)
                               if r["kind"] == "interval" or r["nominal"] == 1 - cfg.risk_level]
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "forecast_metrics.csv", index=False)
    calib = pd.DataFrame(calib_rows)
    calib.to_csv(out / "calibration.csv", index=False)
    summary = []
    for (model, h), g in metrics.groupby(["model", "horizon"]):
        row = {"model": model, "horizon": h, "n_seeds": len(g)}
        for m in ("rmse", "mape", "pinball"):
            mean, lo, hi, _ = mean_ci(g[m])
            row.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / "forecast_summary.csv", index=False)
    csum = []
    for keys, g in calib.groupby(["model", "scenario", "kind", "method", "nominal"]):
        mean, lo, hi, n = mean_ci(g["coverage"])
        csum.append(dict(zip(["model", "scenario", "kind", "method", "nominal"], keys),
                         coverage=mean, coverage_lo=lo, coverage_hi=hi, width=g["width"].mean(), n=n))
    pd.DataFrame(csum).to_csv(out / "calibration_summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
