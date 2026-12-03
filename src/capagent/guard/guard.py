"""Garde-fou : regles metier G1 a G5 appliquees a toute decision avant execution.

Le garde-fou ne fait pas confiance au solveur : il recalcule les charges a partir de la decision.
G1 et G2 declenchent le repli (politique a marge fixe) ; G3, G4 et G5 ecretent la decision.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..config import Config
from ..contracts import Decision, ForecastBundle, ForecastHealth, GuardVerdict, NetworkState, RuleResult
from ..data.routing import Topology


class Guard:
    def __init__(self, cfg: Config, module_cost: np.ndarray, links: list[str]):
        self.cfg = cfg
        self.cost = module_cost
        self.link_idx = {l: i for i, l in enumerate(links)}

    def _loads_after(self, d: Decision, topo: Topology, sizing: np.ndarray) -> np.ndarray:
        load = sizing.copy()
        idx = topo.arc_index
        for rr in d.reroutes:
            load[idx[rr.arc]] -= rr.volume_mbps
            for b in rr.path:
                load[idx[b]] += rr.volume_mbps
        return load

    def check(self, d: Decision, bundle: ForecastBundle | None, health: ForecastHealth | None,
              state: NetworkState, topo: Topology, sizing: np.ndarray, fallback) -> GuardVerdict:
        cfg = self.cfg
        results = []
        # G1 : validite des entrees et de la decision
        problems = []
        if bundle is not None:
            try:
                bundle.validate()
            except ValueError as exc:
                problems.append(f"prevision : {exc}")
        if d.solver_status not in ("optimal", "feasible"):
            problems.append(f"statut solveur {d.solver_status}")
        if not np.all(np.isfinite(sizing)) or np.any(sizing < 0):
            problems.append("charge de dimensionnement invalide")
        results.append(RuleResult("G1", not problems, "; ".join(problems) or "entrees valides"))
        if problems:
            return GuardVerdict("FALLBACK", fallback(), tuple(results))
        # G2 : fiabilite de la prevision
        if health is not None:
            target = 1 - cfg.risk_level
            cov = health.network_coverage
            misses = max(health.consecutive_misses.values()) if health.consecutive_misses else 0
            width = float(np.median(list(health.width_ratio.values()))) if health.width_ratio else 1.0
            ok = cov >= target - cfg.health_eps and misses < cfg.health_max_misses and width <= cfg.health_width_ratio
            results.append(RuleResult("G2", ok, f"couverture {cov:.3f}, ratees consecutives {misses}, "
                                               f"largeur relative {width:.2f}"))
            if not ok:
                return GuardVerdict("FALLBACK", fallback(), tuple(results))
        else:
            results.append(RuleResult("G2", True, "pas d'historique de sante"))
        ext = dict(d.extensions)
        reroutes = list(d.reroutes)
        clipped = False
        # G5 : rythme de changement (applique avant G3 pour que la marge soit verifiee sur la decision finale)
        n_arcs = len({rr.arc for rr in reroutes})
        if n_arcs > cfg.max_rerouted_arcs:
            gain = {}
            for rr in reroutes:
                gain[rr.arc] = gain.get(rr.arc, 0.0) + rr.volume_mbps
            keep = set(sorted(gain, key=gain.get, reverse=True)[:cfg.max_rerouted_arcs])
            reroutes = [rr for rr in reroutes if rr.arc in keep]
            clipped = True
            results.append(RuleResult("G5", False, f"{n_arcs} arcs reroutes, {cfg.max_rerouted_arcs} gardes"))
        else:
            results.append(RuleResult("G5", True, f"{n_arcs} arc(s) reroute(s)"))
        d = dataclasses.replace(d, reroutes=tuple(reroutes))
        # G3 : marge minimale recalculee
        load = self._loads_after(d, topo, sizing)
        added = []
        for li, link in enumerate(topo.links):
            if link in topo.failed_links:
                continue
            arcs = [i for i, l in enumerate(topo.arc_link) if l == link]
            cap = state.capacity[li] + cfg.module_capacity * ext.get(link, 0)
            # Le garde-fou ne s'appuie pas sur la seule prevision : la pointe observee sur la fenetre
            # du repli doit aussi tenir sous la marge, sur les deux sens du lien.
            need = max(max(load[arcs]), cfg.guard_peak_floor * max(state.recent_peak[arcs]))
            if need > cfg.rho_max * cap:
                room = cfg.max_modules_per_link - int(state.modules[li]) - ext.get(link, 0)
                extra = min(room, math.ceil((need / cfg.rho_max - cap) / cfg.module_capacity))
                if extra > 0:
                    ext[link] = ext.get(link, 0) + extra
                    added.append(link)
        if added:
            clipped = True
        results.append(RuleResult("G3", not added, f"modules ajoutes sur {added}" if added else "marge respectee"))
        # G4 : budget du cycle et budget cumule
        cost = sum(self.cost[self.link_idx[l]] * n for l, n in ext.items())
        limit = min(cfg.budget_cycle, cfg.budget_total - state.spent)
        removed = []
        if cost > limit:
            risk = {}
            for l in ext:
                arcs = [i for i, al in enumerate(topo.arc_link) if al == l]
                risk[l] = max(load[arcs]) / state.capacity[self.link_idx[l]]
            for l in sorted(ext, key=risk.get):
                while ext.get(l, 0) > 0 and cost > limit:
                    ext[l] -= 1
                    cost -= self.cost[self.link_idx[l]]
                    removed.append(l)
                if ext.get(l) == 0:
                    del ext[l]
            clipped = True
        results.append(RuleResult("G4", not removed, f"modules retires sur {removed}" if removed
                                  else f"cout {cost:.0f} <= {limit:.0f}"))
        final = dataclasses.replace(d, extensions=ext, cost=float(cost))
        return GuardVerdict("CLIP" if clipped else "ACCEPT", final, tuple(results))
