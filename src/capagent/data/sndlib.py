"""Lecture des fichiers SNDlib au format natif (topologie et matrices dynamiques)."""
from __future__ import annotations

import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_NODE = re.compile(r"^\s*(\S+)\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)")
_LINK = re.compile(
    r"^\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s*\(\s*([\d.]+)\s+([\d.]+)"
)
_DEMAND = re.compile(r"^\s*\S+\s*\(\s*(\S+)\s+(\S+)\s*\)\s+\d+\s+([-\d.eE+]+)")
_TIME = re.compile(r"time\s*=\s*(\d{8}-\d{4})")


@dataclass(frozen=True)
class Link:
    id: str
    a: str
    b: str
    capacity: float      # capacite installee, Mbit/s (0 si absente du fichier)
    module_capacity: float
    module_cost: float


@dataclass(frozen=True)
class Network:
    name: str
    nodes: dict[str, tuple[float, float]]   # id -> (longitude, latitude)
    links: tuple[Link, ...]


def _section(text: str, name: str) -> list[str]:
    start = text.index(f"\n{name} (")
    end = text.index("\n)", start)
    return text[start:end].splitlines()[1:]


def parse_network(path: str | Path, name: str) -> Network:
    text = Path(path).read_text(encoding="utf-8")
    nodes = {}
    for line in _section(text, "NODES"):
        m = _NODE.match(line)
        if m:
            nodes[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    links = []
    for line in _section(text, "LINKS"):
        m = _LINK.match(line)
        if m:
            links.append(Link(m.group(1), m.group(2), m.group(3), float(m.group(4)),
                              float(m.group(5)), float(m.group(6))))
    return Network(name, nodes, tuple(links))


def parse_demand_matrix(text: str) -> tuple[pd.Timestamp, dict[tuple[str, str], float]]:
    t = pd.Timestamp(pd.to_datetime(_TIME.search(text).group(1), format="%Y%m%d-%H%M"), tz="UTC")
    values = {}
    for line in _section(text, "DEMANDS"):
        m = _DEMAND.match(line)
        if m:
            values[(m.group(1), m.group(2))] = float(m.group(3))
    return t, values


def read_dynamic_archive(archive: str | Path, nodes: list[str]) -> pd.DataFrame:
    """Charge toutes les matrices d'une archive .tgz SNDlib.

    Retourne un tableau large : index = horodatage UTC, colonnes = couples "S>D", valeurs en Mbit/s.
    Un couple absent d'une matrice vaut 0 (SNDlib omet les demandes nulles) ; une matrice absente
    produit une ligne manquante, traitee ensuite par l'imputation.
    """
    pairs = [(s, d) for s in nodes for d in nodes if s != d]
    col = {p: i for i, p in enumerate(pairs)}
    times, rows = [], []
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            t, values = parse_demand_matrix(tar.extractfile(member).read().decode("utf-8"))
            row = np.zeros(len(pairs), dtype=np.float64)
            for p, v in values.items():
                if p in col:
                    row[col[p]] = v
            times.append(t)
            rows.append(row)
    df = pd.DataFrame(np.vstack(rows), index=pd.DatetimeIndex(times, name="horodatage"),
                      columns=[f"{s}>{d}" for s, d in pairs])
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df
