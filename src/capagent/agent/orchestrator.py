"""Orchestrateur de l'agent : boucle MAPE-K, un cycle de decision par jour sur la periode de test.

Surveiller : charges observees ; Analyser : prevision calibree et sante de la prevision ;
Planifier : PLNE (ou politique du bras etudie) ; Executer : garde-fou puis simulateur.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..contracts import (SCHEMA_VERSION, ForecastBundle, ForecastHealth, GuardVerdict, NetworkState)
from ..data import scenarios
from ..data.pipeline import Dataset
from ..forecast.base import ForecastData
from ..guard.guard import Guard
from ..planning.planners import FixedMarginPolicy, GreedyPlanner, MilpPlanner
from ..simulation.simulator import Simulator
from ..uncertainty import conformal
from . import experiments

ARMS = {
    # bras : (modele, calibration, planificateur, garde-fou)
    # aci_peak / cqr_peak : borne calibree sur la pointe du cycle ; aci : borne calibree heure par heure
    "classic":          (None, None, "fixed", False),
    "ai_only":          ("dcrnn", "aci_peak", "greedy", False),
    "hybrid":           ("dcrnn", "aci_peak", "milp", True),
    "hybrid_lstm":      ("lstm", "aci_peak", "milp", True),
    "hybrid_sarima":    ("sarima", "aci_peak", "milp", True),
    "hybrid_nograph":   ("dcrnn_nograph", "aci_peak", "milp", True),
    "hybrid_nocalib":   ("dcrnn", "raw", "milp", True),
    "hybrid_cqr":       ("dcrnn", "cqr_peak", "milp", True),
    "hybrid_hourly":    ("dcrnn", "aci", "milp", True),
    "hybrid_noreroute": ("dcrnn", "aci_peak", "milp_noreroute", True),
    "hybrid_noguard":   ("dcrnn", "aci_peak", "milp", False),
    "oracle":           (None, None, "oracle", False),
}


def arm_is_stochastic(arm: str) -> bool:
    model = ARMS[arm][0]
    return model is not None and experiments.is_stochastic(model)


@dataclass
class CycleRecord:
    cycle: int
    issue_time: str
    verdict: str
    policy: str
    modules_added: int
    cost: float
    n_reroutes: int
    reroute_volume_mbps: float
    overload_arc_hours: int
    overload_volume: float
    congestion_arc_hours: int
    slack_mbps: float
    plan_ms: float
    guard_ms: float
    coverage_health: float | None
    rules: list = field(default_factory=list)


class DecisionBounds:
    """Bornes de dimensionnement U[t, arc, h] (quantile superieur calibre) pour les origines du test."""

    def __init__(self, ds: Dataset, sc: scenarios.Scenario, fd_s: ForecastData, model: str, seed: int,
                 calib: str, risk_level: float):
        cfg = ds.cfg
        q, origins = experiments.scenario_forecast(ds, sc, model, seed, fd_s)
        y = fd_s.targets(origins)
        pos = {int(o): i for i, o in enumerate(origins)}
        cal = np.array([pos[o] for o in fd_s.origins("calib")])
        first_test = pos[int(fd_s.origins("test")[0])]
        test = np.arange(first_test, len(origins))
        u = 1 - risk_level
        levels = fd_s.levels
        ui = conformal._level_index(levels, u)
        Q0 = 0.0
        if calib == "raw":
            U = q[test][..., ui]
        elif calib in ("cqr", "split"):
            U = conformal.upper_bound(calib, q[cal], y[cal], q[test], levels, u)
        elif calib == "aci":
            U = conformal.run_aci("upper", q[cal], y[cal], q[test], y[test], levels, u, cfg.aci_gamma)
        elif calib in ("cqr_peak", "aci_peak"):
            # Borne calibree sur la pointe du cycle, la grandeur que le planificateur dimensionne.
            s_cal = conformal.peak_scores(q[cal], y[cal], ui)
            Q0 = conformal.conformal_quantile(s_cal, u)                          # [A]
            if calib == "cqr_peak":
                Qt = np.broadcast_to(Q0, (len(test), len(Q0)))
            else:
                s_test = conformal.peak_scores(q[test], y[test], ui)
                Qt = conformal.run_aci_peak(s_cal, s_test, 1 - u, cfg.aci_gamma, delay=y.shape[2])
            U = np.maximum(q[test][..., ui] + Qt[:, :, None], 0)
            Q0 = np.asarray(Q0)[None, :]
        else:
            raise ValueError(calib)
        med = conformal._level_index(levels, 0.5)
        self.U = U
        self.q = q[test]
        self.median = q[test][..., med]
        ref = np.mean(q[cal][..., ui] - q[cal][..., med], axis=-1) + Q0
        self.width_ref = np.maximum(np.median(ref, axis=0), 0) + 1e-6           # par arc
        self.index = {int(origins[i]): k for k, i in enumerate(test)}
        self.model, self.calib = model, calib

    def at(self, t: int) -> np.ndarray:
        return self.U[self.index[t]]

    def bundle(self, ds: Dataset, t: int) -> ForecastBundle:
        k = self.index[t]
        return ForecastBundle(SCHEMA_VERSION, ds.hours[t], tuple(ds.topo.arcs),
                              tuple(range(1, ds.cfg.horizon_hours + 1)), tuple(ds.cfg.levels),
                              self.q[k], self.model, self.calib)

    def width_ratio(self, t: int) -> np.ndarray:
        k = self.index[t]
        return np.mean(self.U[k] - self.median[k], axis=-1) / self.width_ref


def health_at(bounds: DecisionBounds, y_true: np.ndarray, past: list[int], t: int, cfg: Config,
              arcs: list[str], alive: np.ndarray) -> ForecastHealth | None:
    """Couverture glissante de la borne utilisee aux cycles precedents (cibles deja connues a t)."""
    hits = []
    for to in past[-cfg.health_window_cycles:]:
        U = bounds.at(to)                                       # [A, H]
        y = y_true[to + 1: to + 1 + U.shape[1]].T               # [A, H]
        hits.append(np.where(np.isnan(y), np.nan, (y <= U).astype(float)))
    if not hits:
        return None
    h = np.concatenate(hits, axis=1)                            # [A, heures]
    cov, misses, width = {}, {}, {}
    ratio = bounds.width_ratio(t)
    for i, a in enumerate(arcs):
        if not alive[i]:
            continue
        row = h[i][~np.isnan(h[i])]
        cov[a] = float(row.mean()) if len(row) else 1.0
        n = 0
        for v in row[::-1]:
            if v == 0:
                n += 1
            else:
                break
        misses[a] = n
        width[a] = float(ratio[i])
    return ForecastHealth(cov, width, misses)


def run_arm(ds: Dataset, sc: scenarios.Scenario, arm: str, seed: int = 0, cfg: Config | None = None,
            explainer=None, verbose: bool = False) -> dict:
    cfg = cfg or ds.cfg
    model, calib, planner_kind, use_guard = ARMS[arm]
    y_s, ym_s = scenarios.natural_loads(ds, sc)
    fd_s = ForecastData(ds, y_s, ym_s)
    bounds = DecisionBounds(ds, sc, fd_s, model, seed, calib, cfg.risk_level) if model else None
    topo0 = ds.topo
    sim = Simulator(ds, sc)
    milp = MilpPlanner(cfg, topo0, ds.module_cost, allow_reroute=(planner_kind != "milp_noreroute"))
    greedy = GreedyPlanner(cfg, topo0, ds.module_cost)
    fixed = FixedMarginPolicy(cfg, topo0, ds.module_cost)
    guard = Guard(cfg, ds.module_cost, topo0.links)
    capacity = ds.capacity.astype(float).copy()
    modules = np.zeros(len(topo0.links), dtype=int)
    spent = 0.0
    records, past, decisions = [], [], []
    for k, t in enumerate(scenarios.cycle_origins(ds)):
        t = int(t)
        topo = scenarios.scenario_topology(ds, sc, t + 1)
        alive = np.array([l not in topo.failed_links for l in topo.arc_link])
        w0 = max(0, t - cfg.fixed_window_hours + 1)
        recent = np.nan_to_num(np.nanmax(y_s[w0:t + 1], axis=0)) * alive
        state = NetworkState(capacity.copy(), modules.copy(), topo.failed_links, spent, recent)
        issue = ds.hours[t]
        health, bundle = None, None
        fallback = lambda: fixed.plan(recent, state, topo, k, issue)
        t_plan = time.perf_counter()
        if planner_kind == "fixed":
            decision = fixed.plan(recent, state, topo, k, issue)
            sizing = recent * (1 + cfg.fixed_margin)
        elif planner_kind == "oracle":
            future = np.nanmax(y_s[t + 1:t + 1 + cfg.horizon_hours], axis=0)
            sizing = np.where(np.isnan(future), recent, future) * alive
            decision = milp.plan(sizing, state, topo, k, issue)
        else:
            sizing = np.max(bounds.at(t), axis=1) * alive
            bundle = bounds.bundle(ds, t)
            if planner_kind == "greedy":
                decision = greedy.plan(sizing, state, topo, k, issue)
            else:
                decision = milp.plan(sizing, state, topo, k, issue)
        plan_ms = (time.perf_counter() - t_plan) * 1e3
        t_guard = time.perf_counter()
        if use_guard:
            health = health_at(bounds, y_s, past, t, cfg, topo.arcs, alive)
            verdict = guard.check(decision, bundle, health, state, topo, sizing, fallback)
        else:
            verdict = GuardVerdict("ACCEPT", decision, ())
        guard_ms = (time.perf_counter() - t_guard) * 1e3
        applied = verdict.decision
        sizing_applied = recent * (1 + cfg.fixed_margin) if applied.policy == "fixed_margin" else sizing
        n_mod = 0
        for link, x in applied.extensions.items():
            li = topo0.links.index(link)
            capacity[li] += cfg.module_capacity * x
            modules[li] += x
            n_mod += x
        spent += applied.cost
        outcome = sim.step(t, applied, capacity, sizing_applied)
        past.append(t)
        rec = CycleRecord(k, str(issue), verdict.status, applied.policy, n_mod, applied.cost,
                          len(applied.reroutes), float(sum(r.volume_mbps for r in applied.reroutes)),
                          outcome.overload_arc_hours, outcome.overload_volume, outcome.congestion_arc_hours,
                          float(sum(applied.slack_mbps.values())), plan_ms, guard_ms,
                          health.network_coverage if health else None,
                          [dataclasses.asdict(r) for r in verdict.results])
        records.append(rec)
        decisions.append((verdict, outcome))
        if explainer is not None:
            explainer(verdict, outcome, rec)
        if verbose:
            print(f"cycle {k:2d} {issue:%Y-%m-%d} {verdict.status:8s} {applied.policy:12s} "
                  f"modules+{n_mod} reroutages {len(applied.reroutes)} coût {applied.cost:7.0f} "
                  f"dépassements {outcome.overload_arc_hours:3d} arc.h", flush=True)
    summary = {
        "arm": arm, "scenario": sc.name, "seed": seed, "dataset": ds.cfg.dataset,
        "risk_level": cfg.risk_level, "fixed_margin": cfg.fixed_margin,
        "cycles": len(records),
        "overload_arc_hours": int(sum(r.overload_arc_hours for r in records)),
        "overload_volume": float(sum(r.overload_volume for r in records)),
        "congestion_arc_hours": int(sum(r.congestion_arc_hours for r in records)),
        "cost": float(sum(r.cost for r in records)),
        "modules": int(sum(r.modules_added for r in records)),
        "reroute_cycles": int(sum(1 for r in records if r.n_reroutes > 0)),
        "fallbacks": int(sum(1 for r in records if r.verdict == "FALLBACK")),
        "clips": int(sum(1 for r in records if r.verdict == "CLIP")),
        "plan_ms_mean": float(np.mean([r.plan_ms for r in records])),
        "guard_ms_mean": float(np.mean([r.guard_ms for r in records])),
        "records": [dataclasses.asdict(r) for r in records],
        "_decisions": decisions,
    }
    return summary
