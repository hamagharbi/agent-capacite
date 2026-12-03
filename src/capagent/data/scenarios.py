"""Scenarios de decalage appliques a la fenetre de test (jamais vus pendant le reglage).

Chaque scenario est fixe a partir d'informations connues avant le test (fin du bloc de
calibration) : l'arc le plus charge, le lien le plus charge, le tirage des couples permutes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from .pipeline import Dataset
from .routing import Topology

SPIKE_FACTOR = 1.7          # multiplication des demandes en plateau
SPIKE_RAMP_H = 6
SPIKE_PLATEAU_H = 60
MATRIX_SHARE = 0.30         # part des couples OD permutes
START_DAY = 4               # le scenario commence au debut du 5e cycle du test


@dataclass
class Scenario:
    name: str
    start_hour: int                         # indice horaire du debut
    failed_link: str | None = None
    spike_ods: list[str] = field(default_factory=list)
    permutation: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        if self.name == "spike":
            return f"pic x{SPIKE_FACTOR} sur {len(self.spike_ods)} couples OD"
        if self.name == "failure":
            return f"panne du lien {self.failed_link}"
        if self.name == "matrix":
            return f"permutation de {len(self.permutation)} couples OD"
        return "nominal"


def first_cycle_origin(ds: Dataset) -> int:
    """Premiere origine du test telle que le cycle suivant commence a minuit UTC."""
    t = ds.blocks.test[0] - 1
    while ds.hours[t + 1].hour != 0:
        t += 1
    return t


def cycle_origins(ds: Dataset) -> np.ndarray:
    H = ds.cfg.horizon_hours
    t0 = first_cycle_origin(ds)
    return np.arange(t0, len(ds.hours) - H, 24)


def _recent_mean_load(ds: Dataset) -> np.ndarray:
    s, e = ds.blocks.calib
    return np.nanmean(ds.y_mean[max(s, e - 168):e], axis=0)


def build(ds: Dataset, name: str, seed: int = 0) -> Scenario:
    start = int(cycle_origins(ds)[START_DAY]) + 1
    topo = ds.topo
    if name == "nominal":
        return Scenario(name, start)
    load = _recent_mean_load(ds)
    if name == "spike":
        hot = int(np.argmax(load / ds.arc_capacity))
        R = topo.routing_matrix()
        ods = [od for k, od in enumerate(topo.od_pairs) if R[hot, k] > 0]
        return Scenario(name, start, spike_ods=ods)
    if name == "failure":
        link_load = {}
        for i, l in enumerate(topo.arc_link):
            link_load[l] = link_load.get(l, 0.0) + load[i]
        for link in sorted(link_load, key=link_load.get, reverse=True):
            if nx.is_strongly_connected(topo.graph(without=frozenset({link}))):
                return Scenario(name, start, failed_link=link)
        raise RuntimeError("aucun lien ne peut tomber sans deconnecter le reseau")
    if name == "matrix":
        rng = np.random.default_rng(seed)
        active = [od for od in topo.od_pairs if ds.demand[od].iloc[:1000].sum() > 0]
        chosen = list(rng.choice(active, size=int(MATRIX_SHARE * len(active)), replace=False))
        shuffled = list(rng.permutation(chosen))
        return Scenario(name, start, permutation=dict(zip(chosen, shuffled)))
    raise ValueError(name)


def spike_profile(hours_since_start: np.ndarray) -> np.ndarray:
    """Facteur multiplicatif : montee lineaire, plateau, descente lineaire."""
    x = hours_since_start
    up = np.clip(x / SPIKE_RAMP_H, 0, 1)
    down = np.clip((SPIKE_RAMP_H * 2 + SPIKE_PLATEAU_H - x) / SPIKE_RAMP_H, 0, 1)
    f = np.minimum(up, down)
    return 1 + (SPIKE_FACTOR - 1) * np.where(x < 0, 0, f)


def scenario_demand(ds: Dataset, sc: Scenario) -> pd.DataFrame:
    """Demande au pas natif apres application du scenario (le passe avant le debut est intact)."""
    d = ds.demand
    if sc.name in ("nominal", "failure"):
        return d
    d = d.copy()
    t_start = ds.hours[sc.start_hour]
    after = d.index >= t_start
    if sc.name == "spike":
        hrs = (d.index[after] - t_start) / pd.Timedelta("1h")
        factor = spike_profile(np.asarray(hrs))
        d.loc[after, sc.spike_ods] = d.loc[after, sc.spike_ods].to_numpy() * factor[:, None]
    elif sc.name == "matrix":
        src = list(sc.permutation.keys())
        dst = list(sc.permutation.values())
        d.loc[after, src] = ds.demand.loc[after, dst].to_numpy()
    return d


def scenario_topology(ds: Dataset, sc: Scenario, hour: int) -> Topology:
    if sc.failed_link and hour >= sc.start_hour:
        return ds.topo.with_failure(sc.failed_link)
    return ds.topo


def natural_loads(ds: Dataset, sc: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Charges horaires (max, moyenne) [heure, arc] sous le scenario, sans action de l'agent."""
    d = scenario_demand(ds, sc)
    R0 = ds.topo.routing_matrix()
    loads = d.to_numpy() @ R0.T
    if sc.failed_link:
        R1 = ds.topo.with_failure(sc.failed_link).routing_matrix()
        after = d.index >= ds.hours[sc.start_hour]
        loads[after] = d.to_numpy()[after] @ R1.T
    df = pd.DataFrame(loads, index=d.index)
    steps = 60 // ds.cfg.native_step_min
    hourly = df.resample("1h")
    y_max = hourly.max().to_numpy().copy()
    y_mean = hourly.mean().to_numpy().copy()
    incomplete = hourly.count().to_numpy() < steps
    y_max[incomplete] = np.nan
    y_mean[incomplete] = np.nan
    return y_max, y_mean
