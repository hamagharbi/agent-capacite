"""Configuration d'une experience, lue depuis un fichier YAML et validee au demarrage."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    dataset: str
    network_file: str
    archive: str
    archive_url: str
    native_step_min: int
    # Capacites : "sndlib" garde les valeurs du fichier ; "rule" applique la regle des debits SDH.
    capacity_rule: str = "sndlib"
    rule_peak_util: float = 0.6
    module_capacity: float = 40000.0
    # Facteur d'echelle unique des demandes (hypothese de scenario, identique pour tous les bras) :
    # choisi pour que le centile 99 de l'utilisation de l'arc le plus charge sur le bloc de
    # calibration vaille target_peak_util. None : demandes SNDlib inchangees.
    target_peak_util: float | None = None
    # Nettoyage : une valeur superieure a outlier_factor fois le centile 99 du couple OD, estime sur
    # l'apprentissage, est traitee comme manquante. Avec 100, les changements de niveau reels de GEANT
    # (20 a 60 fois) restent, les pics de mesure (10^3 a 10^5 fois) sont retires.
    outlier_factor: float = 100.0
    max_interp_steps: int = 3
    splits: dict = field(default_factory=lambda: {"train": 0.60, "val": 0.15, "calib": 0.10, "test": 0.15})
    # Fenetre d'entree des modeles : 48 h (168 h coute 3,5 fois plus cher sur CPU pour un gain non mesure)
    window_hours: int = 48
    horizon_hours: int = 24
    report_horizons: tuple = (1, 6, 24)
    levels: tuple = (0.05, 0.25, 0.5, 0.75, 0.95)
    # Entrainement des modeles neuronaux
    seeds: tuple = (0, 1, 2, 3, 4)
    epochs: int = 40
    patience: int = 6
    batch_size: int = 64
    lr: float = 1e-3
    hidden: int = 64
    dcrnn_hidden: int = 32
    diffusion_k: int = 2
    # Calibration
    alpha: float = 0.10                 # intervalle central a 90 %
    aci_gamma: float = 0.01
    # Politique de decision
    risk_level: float = 0.05            # alpha_r : quantile superieur 1 - alpha_r
    rho_max: float = 0.9
    beta: float = 0.5
    k_detours: int = 3
    reroute_penalty: float = 1e-5       # lambda, par Mbit/s x km
    slack_penalty: float = 1e6          # Pi, par Mbit/s
    max_modules_per_link: int = 2
    budget_cycle: float = 5000.0
    budget_total: float = 20000.0
    # Garde-fou
    health_window_cycles: int = 3
    health_eps: float = 0.10
    health_width_ratio: float = 3.0
    health_max_misses: int = 24          # un cycle entier de cibles ratees sur un arc
    max_rerouted_arcs: int = 6
    reroute_hold_cycles: int = 1
    # Repli et bras classique
    fixed_margin: float = 0.10
    fixed_window_hours: int = 168
    # G3 verifie aussi la marge sur la pointe observee (fenetre du repli) multipliee par ce facteur.
    # 1.1 = 1 + fixed_margin : le garde-fou n'est jamais moins prudent que la regle de l'operateur.
    # 0 desactive ce plancher et G3 ne verifie que la borne du previsionniste.
    guard_peak_floor: float = 1.1
    # Explication
    llm_model: str = "qwen2.5:1.5b"
    llm_url: str = "http://localhost:11434"
    llm_timeout_s: float = 60.0

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Champ(s) inconnu(s) dans {path} : {sorted(unknown)}")
        for key in ("report_horizons", "levels", "seeds"):
            if key in raw:
                raw[key] = tuple(raw[key])
        # Le service Ollama a une autre adresse dans docker compose.
        if os.environ.get("CAPAGENT_LLM_URL"):
            raw["llm_url"] = os.environ["CAPAGENT_LLM_URL"]
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if abs(sum(self.splits.values()) - 1.0) > 1e-6:
            raise ValueError("splits : la somme des parts doit valoir 1")
        if list(self.levels) != sorted(self.levels) or not all(0 < q < 1 for q in self.levels):
            raise ValueError("levels : niveaux strictement croissants dans ]0, 1[")
        if not 0 < self.risk_level < 0.5:
            raise ValueError("risk_level : valeur attendue dans ]0, 0.5[")
        if not 0 < self.rho_max <= 1:
            raise ValueError("rho_max : valeur attendue dans ]0, 1]")
        if self.capacity_rule not in ("sndlib", "rule"):
            raise ValueError("capacity_rule : 'sndlib' ou 'rule'")
        if max(self.report_horizons) > self.horizon_hours:
            raise ValueError("report_horizons : horizon superieur a horizon_hours")

    @property
    def processed_dir(self) -> Path:
        return Path("data/processed") / self.dataset

    @property
    def results_dir(self) -> Path:
        return Path("results") / self.dataset
