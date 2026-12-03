"""Objets echanges entre modules (contrat gele) et interfaces des composants interchangeables."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.1"   # 1.0 : horizons (1, 6, 24) ; 1.1 : horizons 1 a 24 pour la planification


@dataclass(frozen=True)
class ForecastBundle:
    schema_version: str
    issue_time: pd.Timestamp          # instant d'emission t, UTC
    arcs: tuple[str, ...]             # ordre fixe de la topologie, ex. "ATLAng>HSTNng"
    horizons_h: tuple[int, ...]       # 1 a 24
    levels: tuple[float, ...]         # niveaux croissants
    values: np.ndarray                # [arc, horizon, niveau], Mbit/s, >= 0
    model: str
    calibration: str | None = None    # None, "split", "cqr" ou "aci"

    def validate(self) -> None:
        """Regles verifiees par les tests de contrat et par la regle G1 du garde-fou."""
        expected = (len(self.arcs), len(self.horizons_h), len(self.levels))
        if self.values.shape != expected:
            raise ValueError(f"forme {self.values.shape}, attendue {expected}")
        if list(self.levels) != sorted(set(self.levels)):
            raise ValueError("niveaux non strictement croissants")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("valeurs non finies")
        if np.any(self.values < 0):
            raise ValueError("valeurs negatives")
        if np.any(np.diff(self.values, axis=-1) < -1e-6):
            raise ValueError("quantiles non croissants")

    def to_json(self) -> str:
        return json.dumps({
            "schema_version": self.schema_version,
            "issue_time": self.issue_time.isoformat(),
            "arcs": list(self.arcs),
            "horizons_h": list(self.horizons_h),
            "levels": list(self.levels),
            "unit": "Mbit/s",
            "values": np.round(self.values, 3).tolist(),
            "model": self.model,
            "calibration": self.calibration,
        })

    @classmethod
    def from_json(cls, text: str) -> "ForecastBundle":
        d = json.loads(text)
        return cls(d["schema_version"], pd.Timestamp(d["issue_time"]), tuple(d["arcs"]),
                   tuple(d["horizons_h"]), tuple(d["levels"]), np.array(d["values"], dtype=float),
                   d["model"], d["calibration"])


@dataclass(frozen=True)
class ForecastHealth:
    rolling_coverage: dict[str, float]    # par arc, sur la fenetre glissante
    width_ratio: dict[str, float]         # largeur courante / largeur mediane en calibration
    consecutive_misses: dict[str, int]

    @property
    def network_coverage(self) -> float:
        return float(np.mean(list(self.rolling_coverage.values()))) if self.rolling_coverage else 1.0


@dataclass(frozen=True)
class Reroute:
    arc: str
    path: tuple[str, ...]                 # arcs du detour
    volume_mbps: float
    extra_km: float


@dataclass(frozen=True)
class Decision:
    cycle: int
    issue_time: pd.Timestamp
    extensions: dict[str, int]            # id_lien -> modules ajoutes ce cycle
    reroutes: tuple[Reroute, ...]
    cost: float
    slack_mbps: dict[str, float]          # ecarts s_a non nuls
    solver_status: str                    # "optimal", "feasible", "error"
    policy: str                           # "milp", "greedy", "fixed_margin", "oracle"
    sizing_load: dict[str, float] = field(default_factory=dict)   # q_a utilise pour dimensionner


@dataclass(frozen=True)
class RuleResult:
    rule: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class GuardVerdict:
    status: Literal["ACCEPT", "CLIP", "FALLBACK"]
    decision: Decision                    # decision reellement appliquee
    results: tuple[RuleResult, ...]


@dataclass
class NetworkState:
    """Etat vu par le planificateur au debut d'un cycle."""

    capacity: np.ndarray                  # par lien, Mbit/s, modules installes compris
    modules: np.ndarray                   # modules installes par lien depuis le debut du test
    failed_links: frozenset[str]
    spent: float                          # cout cumule
    recent_peak: np.ndarray               # par arc : pointe observee sur la fenetre du repli
    previous_reroutes: tuple[Reroute, ...] = ()


@dataclass(frozen=True)
class RiskPolicy:
    risk_level: float                     # alpha_r
    rho_max: float


class Forecaster(Protocol):
    name: str

    def fit(self, data, seed: int) -> None: ...
    def predict(self, origins: np.ndarray) -> np.ndarray: ...   # [origine, arc, horizon, niveau]


class Planner(Protocol):
    def plan(self, bundle: ForecastBundle, state: NetworkState, policy: RiskPolicy) -> Decision: ...
