"""Simulateur d'evaluation : rejoue un cycle de 24 h au pas natif des donnees et compte les
depassements de capacite, une fois les extensions et les reroutages appliques."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..contracts import Decision
from ..data import scenarios
from ..data.pipeline import Dataset


@dataclass
class CycleOutcome:
    hourly_load: np.ndarray        # [24, arc] maximum horaire apres reroutage, NaN si non observe
    utilization: np.ndarray        # [24, arc]
    overload_arc_hours: int        # nombre de couples (arc, heure) au-dessus de la capacite
    overload_volume: float         # somme des exces, Mbit/s x h
    congestion_arc_hours: int      # couples (arc, heure) au-dessus de rho_max
    reroute_mbps_km: float


class Simulator:
    def __init__(self, ds: Dataset, sc: scenarios.Scenario):
        self.ds = ds
        self.sc = sc
        self.demand = scenarios.scenario_demand(ds, sc)
        self.steps = 60 // ds.cfg.native_step_min
        self._R = {}

    def _routing(self, topo):
        key = topo.failed_links
        if key not in self._R:
            self._R[key] = topo.routing_matrix()
        return self._R[key]

    def step(self, origin: int, decision: Decision, link_capacity: np.ndarray, sizing: np.ndarray) -> CycleOutcome:
        ds = self.ds
        topo = scenarios.scenario_topology(ds, self.sc, origin + 1)
        idx = topo.arc_index
        t_from = ds.hours[origin + 1]
        t_to = t_from + pd.Timedelta(hours=24)
        d = self.demand.loc[(self.demand.index >= t_from) & (self.demand.index < t_to)]
        loads = d.to_numpy() @ self._routing(topo).T                  # [pas natif, arc]
        moved_km = 0.0
        for rr in decision.reroutes:
            a = idx[rr.arc]
            if sizing[a] <= 0:
                continue
            frac = min(rr.volume_mbps / sizing[a], ds.cfg.beta)
            moved = frac * loads[:, a]
            loads[:, a] -= moved
            for b in rr.path:
                loads[:, idx[b]] += moved
            moved_km += float(np.nanmean(moved)) * rr.extra_km
        hourly = pd.DataFrame(loads, index=d.index).resample("1h")
        hl = hourly.max().to_numpy().copy()
        hl[hourly.count().to_numpy() < self.steps] = np.nan
        hl = hl[:24]
        cap_idx = {l: i for i, l in enumerate(topo.links)}
        arc_cap = np.array([link_capacity[cap_idx[l]] for l in topo.arc_link])
        failed = np.array([l in topo.failed_links for l in topo.arc_link])
        util = np.where(failed[None, :], 0.0, hl / arc_cap[None, :])
        valid = ~np.isnan(util)
        over = np.where(valid, util > 1.0, False)
        excess = np.where(over, hl - arc_cap[None, :], 0.0)
        cong = np.where(valid, util > ds.cfg.rho_max, False)
        return CycleOutcome(hl, util, int(over.sum()), float(np.nansum(excess)), int(cong.sum()), moved_km)
