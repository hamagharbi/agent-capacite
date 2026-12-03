import dataclasses

import numpy as np
import pandas as pd

from capagent.contracts import ForecastHealth
from capagent.guard.guard import Guard
from capagent.planning.planners import FixedMarginPolicy, GreedyPlanner, MilpPlanner

T = pd.Timestamp("2004-08-20", tz="UTC")


def _sizing(topo, state, frac):
    cap = np.array([state.capacity[topo.links.index(l)] for l in topo.arc_link])
    return cap * frac


def test_no_extension_when_lightly_loaded(cfg, topo, state, module_cost):
    d = MilpPlanner(cfg, topo, module_cost).plan(_sizing(topo, state, np.full(30, 0.3)), state, topo, 0, T)
    assert d.solver_status == "optimal"
    assert d.extensions == {} and d.reroutes == () and d.cost == 0


def test_overloaded_arc_gets_capacity_or_reroute(cfg, topo, state, module_cost):
    frac = np.full(30, 0.3)
    frac[0] = 1.2
    sizing = _sizing(topo, state, frac)
    d = MilpPlanner(cfg, topo, module_cost).plan(sizing, state, topo, 0, T)
    assert d.solver_status == "optimal"
    assert d.extensions or d.reroutes
    assert sum(d.slack_mbps.values()) < 1e-3
    # le garde-fou recalcule les charges : il ne doit rien ajouter a une decision deja sure
    v = Guard(cfg, module_cost, topo.links).check(d, None, None, state, topo, sizing, lambda: None)
    assert v.status in ("ACCEPT", "CLIP")
    assert [r for r in v.results if r.rule == "G3"][0].passed


def test_greedy_adds_one_module(cfg, topo, state, module_cost):
    frac = np.full(30, 0.3)
    frac[4] = 1.5
    d = GreedyPlanner(cfg, topo, module_cost).plan(_sizing(topo, state, frac), state, topo, 0, T)
    assert d.extensions == {topo.arc_link[4]: 1}


def test_fixed_margin_uses_recent_peak(cfg, topo, state, module_cost):
    peak = _sizing(topo, state, np.full(30, 0.85))
    d = FixedMarginPolicy(cfg, topo, module_cost).plan(peak, state, topo, 0, T)
    assert len(d.extensions) == len(topo.links)   # 0.85 x 1.10 > 0.9 sur chaque lien


def test_guard_falls_back_on_bad_health(cfg, topo, state, module_cost):
    sizing = _sizing(topo, state, np.full(30, 0.3))
    d = MilpPlanner(cfg, topo, module_cost).plan(sizing, state, topo, 0, T)
    fb = dataclasses.replace(d, policy="fixed_margin")
    health = ForecastHealth({a: 0.5 for a in topo.arcs}, {a: 1.0 for a in topo.arcs}, {a: 0 for a in topo.arcs})
    v = Guard(cfg, module_cost, topo.links).check(d, None, health, state, topo, sizing, lambda: fb)
    assert v.status == "FALLBACK" and v.decision.policy == "fixed_margin"


def test_guard_falls_back_on_solver_error(cfg, topo, state, module_cost):
    sizing = _sizing(topo, state, np.full(30, 0.3))
    d = MilpPlanner(cfg, topo, module_cost).plan(sizing, state, topo, 0, T)
    bad = dataclasses.replace(d, solver_status="error")
    v = Guard(cfg, module_cost, topo.links).check(bad, None, None, state, topo, sizing, lambda: d)
    assert v.status == "FALLBACK"
    assert not v.results[0].passed


def test_guard_clips_budget(cfg, topo, state, module_cost):
    sizing = _sizing(topo, state, np.full(30, 1.5))
    d = GreedyPlanner(cfg, topo, module_cost).plan(sizing, state, topo, 0, T)
    v = Guard(cfg, module_cost, topo.links).check(d, None, None, state, topo, sizing, lambda: d)
    assert v.decision.cost <= cfg.budget_cycle + 1e-6
    assert v.status == "CLIP"


def test_guard_peak_floor_adds_module(cfg, topo, state, module_cost):
    """Une prevision basse ne dispense pas de la marge sur la pointe observee de la semaine."""
    sizing = _sizing(topo, state, np.full(30, 0.3))
    d = MilpPlanner(cfg, topo, module_cost).plan(sizing, state, topo, 0, T)
    peak = _sizing(topo, state, np.full(30, 0.3))
    peak[6] = 0.95 * peak[6] / 0.3
    st = dataclasses.replace(state, recent_peak=peak)
    v = Guard(cfg, module_cost, topo.links).check(d, None, None, st, topo, sizing, lambda: d)
    assert v.status == "CLIP"
    assert v.decision.extensions == {topo.arc_link[6]: 1}
