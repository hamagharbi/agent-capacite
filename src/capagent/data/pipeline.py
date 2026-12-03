"""Pipeline de donnees : import, nettoyage, routage, charges horaires, capacites, decoupage.

Chaque etape ecrit un fichier dans data/processed/<jeu>/ et n'est pas refaite si le fichier existe.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .routing import Topology
from .sndlib import Network, parse_network, read_dynamic_archive

SDH_RATES = (155.0, 622.0, 2480.0, 9920.0, 39680.0)


def download(cfg: Config) -> Path:
    path = Path(cfg.archive)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Telechargement de {cfg.archive_url}")
        urllib.request.urlretrieve(cfg.archive_url, path)
    return path


@dataclass
class Blocks:
    """Bornes [debut, fin) des quatre blocs, en indices horaires."""

    train: tuple[int, int]
    val: tuple[int, int]
    calib: tuple[int, int]
    test: tuple[int, int]

    def as_dict(self) -> dict:
        return {k: list(getattr(self, k)) for k in ("train", "val", "calib", "test")}


def chronological_blocks(n_hours: int, cfg: Config) -> Blocks:
    """Quatre blocs consecutifs separes par une zone tampon de L + H heures."""
    gap = cfg.window_hours + cfg.horizon_hours
    usable = n_hours - 3 * gap
    sizes = [int(round(usable * cfg.splits[k])) for k in ("train", "val", "calib")]
    bounds, start = [], 0
    for size in sizes:
        bounds.append((start, start + size))
        start += size + gap
    bounds.append((start, n_hours))
    return Blocks(*bounds)


@dataclass
class Dataset:
    cfg: Config
    topo: Topology
    demand: pd.DataFrame          # pas natif, Mbit/s, NaN = manquant
    y_max: np.ndarray             # [heure, arc] maximum horaire, NaN = manquant
    y_mean: np.ndarray
    mask: np.ndarray              # [heure, arc] True si la cible est observee
    hours: pd.DatetimeIndex
    capacity: np.ndarray          # par lien, Mbit/s
    module_cost: np.ndarray       # par lien
    blocks: Blocks
    scale: float

    @property
    def arc_capacity(self) -> np.ndarray:
        idx = {l: i for i, l in enumerate(self.topo.links)}
        return np.array([self.capacity[idx[l]] for l in self.topo.arc_link])

    def filled(self, series: np.ndarray) -> np.ndarray:
        """Serie complete pour les entrees des modeles : un trou est comble par la valeur d'une
        semaine plus tot, puis d'un jour plus tot, puis par interpolation lineaire. Les cibles
        imputees restent masquees dans les pertes et les metriques."""
        df = pd.DataFrame(series)
        for lag in (168, 24):
            df = df.fillna(df.shift(lag))
        df = df.interpolate(limit_direction="both")
        return df.to_numpy()


def _clean(demand: pd.DataFrame, cfg: Config, n_train_rows: int) -> pd.DataFrame:
    freq = f"{cfg.native_step_min}min"
    full = pd.date_range(demand.index.min(), demand.index.max(), freq=freq, tz="UTC", name="horodatage")
    demand = demand.reindex(full)
    # GEANT enregistre les mesures absentes comme des matrices entierement nulles : une matrice
    # dont le total est inferieur a 5 % du total median est traitee comme manquante.
    total = demand.sum(axis=1, min_count=1)
    demand = demand.mask(total < 0.05 * total.median(), np.nan)
    p99 = demand.iloc[:n_train_rows].quantile(0.99)
    floor = p99[p99 > 0].median()
    limit = cfg.outlier_factor * p99.clip(lower=floor)
    demand = demand.mask(demand > limit, np.nan)
    demand = demand.interpolate(limit=cfg.max_interp_steps, limit_area="inside")
    return demand


def _capacities(net: Network, topo: Topology, y_max: np.ndarray, ref: tuple[int, int],
                cfg: Config) -> np.ndarray:
    if cfg.capacity_rule == "sndlib":
        return np.array([l.capacity for l in net.links])
    # Regle documentee pour GEANT (aucune capacite installee dans SNDlib) : plus petit debit SDH
    # tel que le centile 99 de la charge horaire du lien sur le bloc de reference (la calibration,
    # derniere periode connue avant le test, comme pour le facteur d'echelle d'Abilene) reste sous
    # rule_peak_util. Le centile 99 ecarte les quelques heures de mesure aberrante.
    peak = np.nanpercentile(y_max[ref[0]:ref[1]], 99, axis=0)
    caps = []
    for li, link in enumerate(topo.links):
        arcs = [i for i, l in enumerate(topo.arc_link) if l == link]
        need = peak[arcs].max() / cfg.rule_peak_util
        caps.append(next((r for r in SDH_RATES if r >= need), SDH_RATES[-1]))
    return np.array(caps)


def prepare(cfg: Config, force: bool = False) -> Dataset:
    out = cfg.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    net = parse_network(cfg.network_file, cfg.dataset)
    topo = Topology.from_network(net)
    if force or not (out / "meta.json").exists():
        download(cfg)
        raw = read_dynamic_archive(cfg.archive, topo.nodes)
        steps_per_hour = 60 // cfg.native_step_min
        approx_hours = int((raw.index.max() - raw.index.min()) / pd.Timedelta("1h")) + 1
        n_train_rows = chronological_blocks(approx_hours, cfg).train[1] * steps_per_hour
        demand = _clean(raw, cfg, n_train_rows)
        R = topo.routing_matrix()
        loads = pd.DataFrame(demand.to_numpy() @ R.T, index=demand.index, columns=topo.arcs)
        hourly = loads.resample("1h")
        y_max = hourly.max().to_numpy().copy()
        y_mean = hourly.mean().to_numpy().copy()
        complete = hourly.count().to_numpy() == steps_per_hour
        y_max[~complete] = np.nan
        y_mean[~complete] = np.nan
        hours = hourly.max().index
        blocks = chronological_blocks(len(hours), cfg)
        cap = _capacities(net, topo, y_max, blocks.calib, cfg)
        scale = 1.0
        if cfg.target_peak_util:
            arc_cap = np.array([cap[topo.links.index(l)] for l in topo.arc_link])
            c0, c1 = blocks.calib
            peak = np.nanpercentile(np.nanmax(y_max[c0:c1] / arc_cap, axis=1), 99)
            scale = float(cfg.target_peak_util / peak)
            demand, y_max, y_mean = demand * scale, y_max * scale, y_mean * scale
        demand.to_parquet(out / "demand.parquet")
        cols = {}
        for i, a in enumerate(topo.arcs):
            cols[f"max:{a}"] = y_max[:, i]
            cols[f"mean:{a}"] = y_mean[:, i]
        pd.DataFrame(cols, index=hours).to_parquet(out / "loads.parquet")
        meta = {
            "dataset": cfg.dataset,
            "arcs": topo.arcs,
            "links": topo.links,
            "capacity_mbps": cap.tolist(),
            "module_cost": [l.module_cost for l in net.links],
            "scale": scale,
            "blocks": blocks.as_dict(),
            "block_dates": {k: [str(hours[v[0]]), str(hours[v[1] - 1])] for k, v in blocks.as_dict().items()},
            "missing_hours": int(np.isnan(y_max).any(axis=1).sum()),
            "n_hours": len(hours),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load(cfg, topo)


def load(cfg: Config, topo: Topology | None = None) -> Dataset:
    out = cfg.processed_dir
    if topo is None:
        topo = Topology.from_network(parse_network(cfg.network_file, cfg.dataset))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    loads = pd.read_parquet(out / "loads.parquet")
    demand = pd.read_parquet(out / "demand.parquet")
    y_max = loads[[f"max:{a}" for a in topo.arcs]].to_numpy()
    y_mean = loads[[f"mean:{a}" for a in topo.arcs]].to_numpy()
    b = meta["blocks"]
    blocks = Blocks(*(tuple(b[k]) for k in ("train", "val", "calib", "test")))
    return Dataset(cfg, topo, demand, y_max, y_mean, ~np.isnan(y_max), loads.index,
                   np.array(meta["capacity_mbps"]), np.array(meta["module_cost"]), blocks, meta["scale"])
