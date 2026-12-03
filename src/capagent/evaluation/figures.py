"""Figures (PDF vectoriel + PNG) et tableaux du rapport, generes depuis results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..agent import experiments, orchestrator
from ..config import Config
from ..data import pipeline, scenarios
from ..forecast.base import ForecastData
from ..uncertainty import conformal

OUT = Path("results/figures")

# Palette categorielle validee, ordre fixe : une couleur suit une entite dans toutes les figures.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_STYLE = {
    "dcrnn": (C[0], "o", "-", "DCRNN"), "lstm": (C[1], "s", "-", "LSTM partagé"),
    "sarima": (C[2], "^", "--", "SARIMA"), "ets": (C[3], "v", "--", "Holt-Winters"),
    "naive": (C[4], "D", ":", "Naïf saisonnier"), "dcrnn_nograph": (C[5], "P", "-.", "DCRNN sans graphe"),
    "dcrnn_nocal": (C[6], "X", "-.", "DCRNN sans calendrier"),
}
ARM_STYLE = {
    "hybrid": (C[0], "o", "Agent hybride"), "classic": (C[1], "s", "Classique seule"),
    "ai_only": (C[2], "^", "IA seule"), "oracle": ("#8c8c8c", "*", "Oracle"),
}
METHOD_STYLE = {"raw": (C[1], "s", "brut"), "split": (C[3], "v", "split"),
                "cqr": (C[2], "^", "CQR"), "aci": (C[0], "o", "ACI")}
SCEN_LABEL = {"nominal": "Nominal", "spike": "Pic", "failure": "Panne", "matrix": "Matrice"}


def _style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "axes.axisbelow": True,
    })


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def _err(g, m):
    return [np.maximum(g[m] - g[f"{m}_lo"], 0), np.maximum(g[f"{m}_hi"] - g[m], 0)]


def fig_forecast_error(cfg: Config):
    df = pd.read_csv(cfg.results_dir / "tables" / "forecast_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, m, lab in zip(axes, ("rmse", "pinball"), ("RMSE (Mbit/s)", "Perte pinball moyenne (Mbit/s)")):
        for model, (col, mk, ls, name) in MODEL_STYLE.items():
            g = df[df.model == model].sort_values("horizon")
            if g.empty:
                continue
            ax.errorbar(np.arange(len(g)), g[m], yerr=_err(g, m), color=col, marker=mk, ls=ls, capsize=2,
                        label=name)
        ax.set_xticks(range(len(cfg.report_horizons)), [f"{h} h" for h in cfg.report_horizons])
        ax.set_xlabel("Horizon")
        ax.set_ylabel(lab)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, f"{cfg.dataset}_forecast_error")


def fig_calibration(cfg: Config, model="dcrnn"):
    df = pd.read_csv(cfg.results_dir / "tables" / "calibration_summary.csv")
    df = df[(df.model == model) & (df.scenario == "nominal")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, kind, title in zip(axes, ("interval", "upper"),
                               ("Intervalle central", "Borne supérieure unilatérale")):
        g0 = df[df.kind == kind]
        lims = (0.4, 1.0) if kind == "interval" else (0.7, 1.0)
        ax.plot(lims, lims, color=INK2, lw=0.8, ls=":", label="nominal")
        for method, (col, mk, name) in METHOD_STYLE.items():
            g = g0[g0.method == method].sort_values("nominal")
            if g.empty:
                continue
            ax.errorbar(g.nominal, g.coverage, yerr=_err(g, "coverage"), color=col, marker=mk, capsize=2,
                        label=name)
        ax.set_xlim(*lims)
        ax.set_ylim(lims[0], 1.0)
        ax.set_xlabel("Couverture nominale")
        ax.set_ylabel("Couverture observée (test)")
        ax.set_title(title, color=INK)
    axes[0].legend(loc="lower right")
    _save(fig, f"{cfg.dataset}_calibration")


PEAK_STYLE = {"raw": (C[1], "quantile 0,95 brut"), "hourly": (C[3], "CQR horaire"),
              "cqr": (C[2], "CQR de pointe"), "aci": (C[0], "ACI de pointe")}


def fig_peak_coverage(cfg: Config, model="dcrnn", u=0.95):
    """Couverture de la pointe du cycle par scenario : la grandeur que le planificateur dimensionne."""
    df = pd.read_csv(cfg.results_dir / "tables" / "calibration_summary.csv")
    df = df[(df.model == model) & (df.kind == "peak") & np.isclose(df.nominal, u)]
    scns = [s for s in SCEN_LABEL if s in set(df.scenario)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.8 / len(PEAK_STYLE)
    for i, (method, (col, name)) in enumerate(PEAK_STYLE.items()):
        g = df[df.method == method].set_index("scenario").reindex(scns)
        x = np.arange(len(scns)) + (i - (len(PEAK_STYLE) - 1) / 2) * w
        ax.bar(x, g.coverage, width=w * 0.88, color=col, label=name, yerr=_err(g, "coverage"),
               error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": INK})
    ax.axhline(u, color=INK, lw=0.8, ls=":")
    ax.text(len(scns) - 0.5, u + 0.005, "nominal 0,95", color=INK2, fontsize=6.5, ha="right", va="bottom")
    ax.set_xticks(range(len(scns)), [SCEN_LABEL[s] for s in scns])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Couverture de la pointe du cycle")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, f"{cfg.dataset}_peak_coverage")


def fig_coverage_shift(cfg: Config, model="dcrnn", seed=0, scen="failure", h=0):
    """Couverture glissante (24 h) de l'intervalle a 90 % a l'horizon h+1, CQR fige contre ACI."""
    ds = pipeline.load(cfg)
    sc = scenarios.build(ds, scen)
    y_s, ym_s = scenarios.natural_loads(ds, sc)
    fd = ForecastData(ds, y_s, ym_s)
    q, origins = experiments.scenario_forecast(ds, sc, model, seed, fd)
    y = fd.targets(origins)
    pos = {int(o): i for i, o in enumerate(origins)}
    cal = np.array([pos[o] for o in fd.origins("calib")])
    test = np.array([pos[o] for o in fd.origins("test")])
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    t = (origins[test] - sc.start_hour) / 24
    for method in ("cqr", "aci"):
        if method == "aci":
            lo, hi = conformal.run_aci("interval", q[cal], y[cal], q[test[0]:], y[test[0]:], fd.levels, 0.9,
                                       cfg.aci_gamma)
            lo, hi = lo[: len(test)], hi[: len(test)]
        else:
            lo, hi = conformal.interval(method, q[cal], y[cal], q[test], fd.levels, 0.9)
        yt = y[test]
        hit = np.where(np.isnan(yt), np.nan, ((yt >= lo) & (yt <= hi)).astype(float))
        roll = pd.Series(np.nanmean(hit[:, :, h], axis=1)).rolling(24, min_periods=12).mean()
        col, _, name = METHOD_STYLE[method]
        ax.plot(t, roll, color=col, label=name, lw=1.3)
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    if scen == "spike":
        ax.axvspan(0, 66 / 24, color="#efefef", zorder=0, lw=0)
    else:
        ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Jours depuis le début du scénario")
    ax.set_ylabel("Couverture glissante sur 24 h")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, f"{cfg.dataset}_coverage_{scen}")


def fig_frontier(cfg: Config):
    path = cfg.results_dir / "tables" / "frontier.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    camp = pd.read_csv(cfg.results_dir / "tables" / "campaign.csv")
    names = list(dict.fromkeys(df.scenario))
    fig, axes = plt.subplots(1, len(names), figsize=(7.0, 2.5))
    for ax, scn in zip(np.atleast_1d(axes), names):
        g = df[df.scenario == scn]
        for arm in ("classic", "ai_only", "hybrid"):
            a = g[g.arm == arm].groupby("value")[["cost", "overload_arc_hours"]].mean().reset_index()
            if a.empty:
                continue
            col, mk, name = ARM_STYLE[arm]
            ax.plot(a.cost, a.overload_arc_hours, color=col, marker=mk, label=name)
            if arm != "ai_only":
                for _, r in a.iterrows():
                    lab = f"m={r.value:.2f}" if arm == "classic" else f"α={r.value:.2f}"
                    ax.annotate(lab, (r.cost, r.overload_arc_hours), fontsize=5.5, color=INK2,
                                xytext=(3, 3), textcoords="offset points")
        o = camp[(camp.scenario == scn) & (camp.arm == "oracle")]
        if not o.empty:
            col, mk, name = ARM_STYLE["oracle"]
            ax.plot(o.cost, o.overload_arc_hours, color=col, marker=mk, ms=9, ls="none", label=name)
        ax.set_title(f"Scénario {SCEN_LABEL[scn].lower()}", color=INK)
        ax.set_xlabel("Coût des extensions")
        ax.set_ylabel("Dépassements (arc-heures)")
    np.atleast_1d(axes)[-1].legend(loc="upper right")
    _save(fig, f"{cfg.dataset}_frontier")


def fig_arms(cfg: Config, arms=("classic", "ai_only", "hybrid", "oracle"), name="three_arms"):
    camp = pd.read_csv(cfg.results_dir / "tables" / "campaign.csv")
    scns = [s for s in SCEN_LABEL if s in set(camp.scenario)]
    arms = [a for a in arms if a in set(camp.arm)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    w = 0.8 / len(arms)
    for ax, m, lab in zip(axes, ("overload_arc_hours", "cost"), ("Dépassements (arc-heures)", "Coût des extensions")):
        for i, arm in enumerate(arms):
            g = camp[camp.arm == arm].set_index("scenario").reindex(scns)
            col, _, label = ARM_STYLE[arm]
            x = np.arange(len(scns)) + (i - (len(arms) - 1) / 2) * w
            ax.bar(x, g[m], width=w * 0.9, color=col, label=label, yerr=_err(g, m),
                   error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": INK})
        ax.set_xticks(range(len(scns)), [SCEN_LABEL[s] for s in scns])
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, f"{cfg.dataset}_{name}")


def fig_timeline(cfg: Config, scen="spike", seed=0):
    """Utilisation horaire de l'arc le plus charge pendant le test, sans action, bras classique et hybride."""
    ds = pipeline.load(cfg)
    sc = scenarios.build(ds, scen)
    y_s, _ = scenarios.natural_loads(ds, sc)
    t0 = int(scenarios.cycle_origins(ds)[0]) + 1
    cap = ds.arc_capacity
    base = y_s[t0:] / cap
    hot = int(np.nanargmax(np.nanmax(base, axis=0)))
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    x = (np.arange(len(base)) + t0 - sc.start_hour) / 24
    ax.plot(x, base[:, hot], color="#b3b3b3", lw=0.9, label="sans extension (capacité initiale)")
    for arm, mark_y in (("classic", 1.42), ("hybrid", 1.34)):
        s = orchestrator.run_arm(ds, sc, arm, seed)
        u = np.concatenate([o.utilization[:, hot] for _, o in s["_decisions"]])
        xx = (np.arange(len(u)) + t0 - sc.start_hour) / 24
        col, _, label = ARM_STYLE[arm]
        ax.plot(xx, u, color=col, lw=1.0, label=label)
        for r in s["records"]:
            day = (t0 + 24 * r["cycle"] - sc.start_hour) / 24
            if r["modules_added"]:
                ax.plot(day, mark_y, marker="|", ms=7, mew=1.5, color=col)
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.text(x[0], 1.015, "capacité", color=INK2, fontsize=6.5, va="bottom")
    ax.set_xlabel("Jours depuis le début du scénario (traits : cycles avec extension)")
    ax.set_ylabel(f"Utilisation {ds.topo.arcs[hot]}")
    ax.legend(loc="upper right", ncol=3)
    _save(fig, f"{cfg.dataset}_timeline_{scen}")


def make_all(cfgs: list[Config]):
    _style()
    for cfg in cfgs:
        tab = cfg.results_dir / "tables"
        jobs = [fig_forecast_error, fig_calibration, fig_peak_coverage, fig_arms, fig_frontier]
        if cfg.dataset == "abilene":
            jobs += [fig_coverage_shift, fig_timeline]
        for fn in jobs:
            name = fn.__name__
            if not tab.exists():
                break
            try:
                fn(cfg)
                print(f"[figures] {cfg.dataset} {name}")
            except (FileNotFoundError, KeyError) as exc:
                print(f"[figures] {cfg.dataset} {name} ignorée : {exc}")
