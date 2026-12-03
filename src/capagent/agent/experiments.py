"""Entrainement des previsionnistes et production des previsions par scenario (avec cache)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import Config
from ..data import scenarios
from ..data.pipeline import Dataset
from ..forecast.base import ForecastData, load_forecast, save_forecast
from ..forecast.neural import NeuralForecaster
from ..forecast.statistical import HoltWinters, Sarima, SeasonalNaive

STATISTICAL = {"naive": SeasonalNaive, "ets": HoltWinters, "sarima": Sarima}
NEURAL = {"lstm": ("lstm", True, True), "dcrnn": ("dcrnn", True, True),
          "dcrnn_nograph": ("dcrnn", False, True), "dcrnn_nocal": ("dcrnn", True, False)}
ALL_MODELS = list(STATISTICAL) + list(NEURAL)


def is_stochastic(model: str) -> bool:
    return model in NEURAL


def model_seeds(cfg: Config, model: str) -> tuple[int, ...]:
    return cfg.seeds if is_stochastic(model) else (0,)


def _fd(ds: Dataset, sc: scenarios.Scenario | None) -> ForecastData:
    if sc is None or sc.name == "nominal":
        return ForecastData(ds)
    y_max, y_mean = scenarios.natural_loads(ds, sc)
    return ForecastData(ds, y_max, y_mean)


def forecast_path(cfg: Config, scenario: str, model: str, seed: int) -> Path:
    return cfg.results_dir / "forecasts" / scenario / f"{model}_s{seed}.npz"


def model_path(cfg: Config, model: str, seed: int) -> Path:
    return cfg.results_dir / "models" / f"{model}_s{seed}.pt"


def train_model(ds: Dataset, model: str, seed: int, log: dict, reuse: bool = False) -> None:
    """Entraine un modele sur le jeu nominal, enregistre ses poids et ses previsions nominales.
    Avec reuse, un modele neuronal dont les poids existent deja est recharge au lieu d'etre reentraine."""
    cfg = ds.cfg
    fd = ForecastData(ds)
    origins = fd.eval_origins()
    t0 = time.perf_counter()
    if model in STATISTICAL:
        m = STATISTICAL[model](fd)
        m.fit(seed)
        info = {"train_time_s": time.perf_counter() - t0, "order": getattr(m, "order", None)}
    else:
        kind, g, c = NEURAL[model]
        m = NeuralForecaster(fd, kind, use_graph=g, use_calendar=c)
        path = model_path(cfg, model, seed)
        if reuse and path.exists():
            m.load(path)
            info = log.get(f"{model}_s{seed}", {"reused_weights": True})
        else:
            m.fit(seed)
            m.save(path)
            info = {"train_time_s": m.train_time_s, "epochs": m.epochs_run, "val_loss": m.val_loss,
                    "n_params": m.n_params, "device": str(m.device)}
    q = m.predict(origins)
    save_forecast(forecast_path(cfg, "nominal", model, seed), q, origins, fd.levels)
    log[f"{model}_s{seed}"] = info


def train_all(ds: Dataset, models: list[str], seeds: tuple[int, ...] | None = None, force: bool = False) -> dict:
    cfg = ds.cfg
    log_path = cfg.results_dir / "training_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for model in models:
        for seed in (seeds if (seeds is not None and is_stochastic(model)) else model_seeds(cfg, model)):
            if not force and forecast_path(cfg, "nominal", model, seed).exists():
                continue
            reuse = not force and model in NEURAL and model_path(cfg, model, seed).exists()
            print(f"[train] {cfg.dataset} {model} graine {seed}" + (" (poids existants)" if reuse else ""), flush=True)
            train_model(ds, model, seed, log, reuse=reuse)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(log, indent=2))
    return log


def scenario_forecast(ds: Dataset, sc: scenarios.Scenario, model: str, seed: int,
                      fd: ForecastData | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Previsions [origine, arc, horizon, niveau] sur les series du scenario (modele deja entraine)."""
    cfg = ds.cfg
    path = forecast_path(cfg, sc.name, model, seed)
    if path.exists():
        return load_forecast(path)
    if sc.name == "nominal":
        raise FileNotFoundError(f"{path} absent : lancer d'abord la commande train")
    fd = fd or _fd(ds, sc)
    origins = fd.eval_origins()
    if model in STATISTICAL:
        m = STATISTICAL[model](fd)
        m.fit(seed)
    else:
        kind, g, c = NEURAL[model]
        m = NeuralForecaster(fd, kind, use_graph=g, use_calendar=c)
        m.load(model_path(cfg, model, seed))
    q = m.predict(origins)
    save_forecast(path, q, origins, fd.levels)
    return q.astype(np.float64), origins
