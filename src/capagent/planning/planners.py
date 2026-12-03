"""Planificateurs de capacite.

MilpPlanner       : PLNE extensions + reroutages a partir d'une charge de dimensionnement (agent hybride).
GreedyPlanner     : modules ajoutes jusqu'a couvrir la charge, sans reroutage (bras IA seule).
FixedMarginPolicy : pointe observee majoree d'une marge fixe (bras classique et repli du garde-fou).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pulp

from ..config import Config
from ..contracts import Decision, NetworkState, Reroute
from ..data.routing import Topology


def _solver(time_limit: float = 10.0):
    try:
        solver = pulp.HiGHS(msg=False, timeLimit=time_limit)
        if solver.available():
            return solver
    except Exception:
        pass
    return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)


def _var(prob, name: str, low=0.0, up=None, cat: str = "Continuous"):
    """Variable compatible PuLP 3 (LpVariable) et PuLP 4 (LpProblem.add_variable)."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, low, up, cat=cat)
    return pulp.LpVariable(name, low, up, cat=cat)


class _Base:
    def __init__(self, cfg: Config, topo: Topology, module_cost: np.ndarray):
        self.cfg = cfg
        self.topo = topo
        self.cost = module_cost
        self.M = cfg.module_capacity
        self.link_idx = {l: i for i, l in enumerate(topo.links)}
        self.last_solve_ms = 0.0

    def arc_capacity(self, link_capacity: np.ndarray, topo: Topology) -> np.ndarray:
        return np.array([link_capacity[self.link_idx[l]] for l in topo.arc_link])

    def modules_needed(self, sizing: np.ndarray, state: NetworkState, topo: Topology) -> dict[str, int]:
        """Plus petit nombre de modules par lien tel que sizing <= rho_max * capacite sur ses deux arcs."""
        rho = self.cfg.rho_max
        out = {}
        for li, link in enumerate(topo.links):
            if link in topo.failed_links:
                continue
            arcs = [i for i, l in enumerate(topo.arc_link) if l == link]
            need = max(sizing[arcs])
            cap = state.capacity[li]
            room = self.cfg.max_modules_per_link - int(state.modules[li])
            x = max(0, math.ceil((need / rho - cap) / self.M)) if need > rho * cap else 0
            x = min(x, room)
            if x > 0:
                out[link] = x
        return out


class GreedyPlanner(_Base):
    name = "greedy"

    def plan(self, sizing: np.ndarray, state: NetworkState, topo: Topology, cycle: int,
             issue_time: pd.Timestamp) -> Decision:
        t0 = time.perf_counter()
        ext = self.modules_needed(sizing, state, topo)
        cost = float(sum(self.cost[self.link_idx[l]] * x for l, x in ext.items()))
        self.last_solve_ms = (time.perf_counter() - t0) * 1e3
        return Decision(cycle, issue_time, ext, (), cost, {}, "optimal", "greedy",
                        dict(zip(topo.arcs, map(float, sizing))))


class FixedMarginPolicy(_Base):
    name = "fixed_margin"

    def plan(self, recent_peak: np.ndarray, state: NetworkState, topo: Topology, cycle: int,
             issue_time: pd.Timestamp) -> Decision:
        sizing = recent_peak * (1 + self.cfg.fixed_margin)
        ext = self.modules_needed(sizing, state, topo)
        cost = float(sum(self.cost[self.link_idx[l]] * x for l, x in ext.items()))
        return Decision(cycle, issue_time, ext, (), cost, {}, "optimal", "fixed_margin",
                        dict(zip(topo.arcs, map(float, sizing))))


class MilpPlanner(_Base):
    """min  sum_l kappa_l x_l + lambda sum delta_p r_ap + Pi sum s_a
    s.c. l_b = q_b - sum_p r_bp + sum_{(a,p): b in p} r_ap
         l_b <= rho_max (c_b + M x_pi(b)) + s_b
         sum_p r_ap <= beta q_a
         sum_l kappa_l x_l <= budget"""

    name = "milp"

    def __init__(self, cfg, topo, module_cost, allow_reroute: bool = True):
        super().__init__(cfg, topo, module_cost)
        self.allow_reroute = allow_reroute
        self._detours = {}

    def detours(self, topo: Topology):
        key = topo.failed_links
        if key not in self._detours:
            self._detours[key] = topo.detours(self.cfg.k_detours)
        return self._detours[key]

    def plan(self, sizing: np.ndarray, state: NetworkState, topo: Topology, cycle: int,
             issue_time: pd.Timestamp, budget: float | None = None) -> Decision:
        cfg = self.cfg
        t0 = time.perf_counter()
        arcs = topo.arcs
        A = len(arcs)
        cap = self.arc_capacity(state.capacity, topo)
        alive = np.array([l not in topo.failed_links for l in topo.arc_link])
        budget = min(cfg.budget_cycle, cfg.budget_total - state.spent) if budget is None else budget
        prob = pulp.LpProblem("capacite", pulp.LpMinimize)
        x = {}
        for li, link in enumerate(topo.links):
            if link in topo.failed_links:
                continue
            room = cfg.max_modules_per_link - int(state.modules[li])
            x[link] = _var(prob, f"x_{li}", 0, max(room, 0), cat="Integer")
        s = [_var(prob, f"s_{a}", 0) for a in range(A)]
        r = {}
        paths = self.detours(topo) if self.allow_reroute else {}
        rho = cfg.rho_max
        for a in range(A):
            # Un reroutage n'est envisage que pour un arc proche de sa limite.
            if not alive[a] or sizing[a] <= 0.5 * rho * cap[a]:
                continue
            for p, (path, extra) in enumerate(paths.get(arcs[a], [])):
                r[(a, p)] = _var(prob, f"r_{a}_{p}", 0)
        inflow = {b: [] for b in range(A)}
        idx = topo.arc_index
        for (a, p), var in r.items():
            for b_name in paths[arcs[a]][p][0]:
                inflow[idx[b_name]].append(var)
        for b in range(A):
            if not alive[b]:
                continue
            out_b = [var for (a, p), var in r.items() if a == b]
            load_b = sizing[b] - pulp.lpSum(out_b) + pulp.lpSum(inflow[b])
            link = topo.arc_link[b]
            prob += load_b <= rho * (cap[b] + self.M * x[link]) + s[b]
            if out_b:
                prob += pulp.lpSum(out_b) <= cfg.beta * sizing[b]
        link_cost = pulp.lpSum(self.cost[self.link_idx[l]] * v for l, v in x.items())
        prob += link_cost <= max(budget, 0.0)
        prob.setObjective(link_cost
                 + cfg.reroute_penalty * pulp.lpSum(paths[arcs[a]][p][1] * v for (a, p), v in r.items())
                 + cfg.slack_penalty * pulp.lpSum(s))
        result = prob.solve(_solver())
        # PuLP 3 renvoie un entier, PuLP 4 un objet LpSolveStats qui porte le statut.
        status = getattr(result, "status", result)
        has_solution = getattr(result, "has_solution", status == 1)
        status_txt = "optimal" if status == 1 else ("feasible" if has_solution else "error")
        if status_txt == "error":
            self.last_solve_ms = (time.perf_counter() - t0) * 1e3
            return Decision(cycle, issue_time, {}, (), 0.0, {}, "error", "milp", {})
        ext = {l: int(round(v.value() or 0)) for l, v in x.items() if (v.value() or 0) > 0.5}
        reroutes = []
        for (a, p), v in r.items():
            val = v.value() or 0.0
            if val > 1.0:
                path, extra = paths[arcs[a]][p]
                reroutes.append(Reroute(arcs[a], tuple(path), float(val), float(extra)))
        slack = {arcs[b]: float(s[b].value()) for b in range(A) if (s[b].value() or 0) > 1e-3}
        cost = float(sum(self.cost[self.link_idx[l]] * n for l, n in ext.items()))
        self.last_solve_ms = (time.perf_counter() - t0) * 1e3
        return Decision(cycle, issue_time, ext, tuple(reroutes), cost, slack, status_txt, "milp",
                        dict(zip(arcs, map(float, sizing))))
