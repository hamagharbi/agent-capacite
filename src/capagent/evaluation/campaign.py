"""Campagnes d'evaluation reseau : ablation a trois bras, scenarios, frontiere cout/risque,
surcout des modules et evaluation de l'explicateur."""
from __future__ import annotations

import dataclasses
import json
import time
import tracemalloc

import numpy as np
import pandas as pd

from ..agent import experiments, orchestrator
from ..agent.journal import RunLogger
from ..config import Config
from ..data import pipeline, scenarios
from ..forecast.base import ForecastData
from ..uncertainty import conformal
from .stats import mean_ci

SCENARIOS = ("nominal", "spike", "failure", "matrix")
ARMS_MAIN = ("classic", "ai_only", "hybrid", "hybrid_nograph", "hybrid_nocalib", "hybrid_cqr", "hybrid_hourly",
             "hybrid_noreroute", "hybrid_noguard", "hybrid_lstm", "hybrid_sarima", "oracle")
ARMS_GEN = ("classic", "ai_only", "hybrid", "hybrid_lstm", "hybrid_sarima", "oracle")
METRICS = ("overload_arc_hours", "overload_volume", "congestion_arc_hours", "cost", "modules",
           "reroute_cycles", "fallbacks", "clips", "plan_ms_mean", "guard_ms_mean")


def _available(cfg: Config, arm: str, seed: int) -> bool:
    model = orchestrator.ARMS[arm][0]
    if model is None:
        return True
    if experiments.is_stochastic(model):
        return experiments.model_path(cfg, model, seed).exists()
    return experiments.forecast_path(cfg, "nominal", model, 0).exists()


def _seeds(cfg: Config, arm: str, seeds) -> tuple[int, ...]:
    if not orchestrator.arm_is_stochastic(arm):
        return (0,)
    return tuple(seeds) if seeds else cfg.seeds


def _save(cfg: Config, s: dict, tag: str = "runs") -> None:
    path = cfg.results_dir / tag / s["scenario"] / f"{s['arm']}_s{s['seed']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, indent=1))


def summarize(cfg: Config, tag: str = "runs") -> pd.DataFrame:
    rows = []
    for f in sorted((cfg.results_dir / tag).glob("*/*.json")):
        s = json.loads(f.read_text())
        rows.append({k: s[k] for k in ("scenario", "arm", "seed", *METRICS)})
    df = pd.DataFrame(rows)
    out = []
    for (scn, arm), g in df.groupby(["scenario", "arm"]):
        row = {"scenario": scn, "arm": arm, "n": len(g)}
        for m in METRICS:
            mean, lo, hi, _ = mean_ci(g[m])
            row.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
        out.append(row)
    table = pd.DataFrame(out)
    (cfg.results_dir / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.results_dir / "tables" / "campaign.csv", index=False)
    return table


def run(cfg: Config, scenario_names=None, arms=None, seeds=None) -> pd.DataFrame:
    ds = pipeline.load(cfg)
    names = scenario_names or SCENARIOS
    arms = arms or (ARMS_MAIN if cfg.dataset == "abilene" else ARMS_GEN)
    logger = RunLogger()
    for name in names:
        sc = scenarios.build(ds, name)
        for arm in arms:
            for seed in _seeds(cfg, arm, seeds):
                if not _available(cfg, arm, seed):
                    print(f"[campaign] {arm} graine {seed} : modèle absent, ignoré")
                    continue
                t0 = time.perf_counter()
                s = orchestrator.run_arm(ds, sc, arm, seed)
                _save(cfg, s)
                logger.log_run(s, dataclasses.asdict(cfg))
                print(f"[campaign] {cfg.dataset} {name:8s} {arm:17s} s{seed} dépassements "
                      f"{s['overload_arc_hours']:4d} coût {s['cost']:7.0f} replis {s['fallbacks']:2d} "
                      f"({time.perf_counter() - t0:.1f} s)", flush=True)
    logger.close()
    table = summarize(cfg)
    cols = ["scenario", "arm", "n", "overload_arc_hours", "overload_volume", "cost", "fallbacks"]
    print(table[cols].round(1).to_string(index=False))
    return table


def frontier(cfg: Config, names=("nominal", "spike")) -> pd.DataFrame:
    """Frontiere cout/risque : niveau de risque alpha_r pour les bras appris, marge fixe pour le classique."""
    ds = pipeline.load(cfg)
    rows = []
    for name in names:
        sc = scenarios.build(ds, name)
        for alpha in (0.25, 0.10, 0.05, 0.02, 0.01):
            c = dataclasses.replace(cfg, risk_level=alpha)
            for arm in ("hybrid", "ai_only"):
                for seed in cfg.seeds:
                    if not _available(cfg, arm, seed):
                        continue
                    s = orchestrator.run_arm(ds, sc, arm, seed, cfg=c)
                    rows.append({"scenario": name, "arm": arm, "param": "risk_level", "value": alpha,
                                 "seed": seed, "cost": s["cost"], "overload_arc_hours": s["overload_arc_hours"],
                                 "overload_volume": s["overload_volume"], "fallbacks": s["fallbacks"]})
        for margin in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50):
            c = dataclasses.replace(cfg, fixed_margin=margin)
            s = orchestrator.run_arm(ds, sc, "classic", 0, cfg=c)
            rows.append({"scenario": name, "arm": "classic", "param": "fixed_margin", "value": margin,
                         "seed": 0, "cost": s["cost"], "overload_arc_hours": s["overload_arc_hours"],
                         "overload_volume": s["overload_volume"], "fallbacks": 0})
        print(f"[frontier] {cfg.dataset} {name} terminé", flush=True)
    df = pd.DataFrame(rows)
    (cfg.results_dir / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.results_dir / "tables" / "frontier.csv", index=False)
    return df


def overhead(cfg: Config, n_cycles: int = 20) -> pd.DataFrame:
    """Latence par cycle de chaque module de l'agent hybride, sur la meme machine que les autres bras."""
    from ..forecast.neural import NeuralForecaster
    from ..forecast.statistical import Sarima
    ds = pipeline.load(cfg)
    fd = ForecastData(ds)
    cyc = scenarios.cycle_origins(ds)[:n_cycles]
    rows = []

    def timed(name, fn, reps):
        ts = []
        tracemalloc.start()
        for r in reps:
            t0 = time.perf_counter()
            fn(r)
            ts.append((time.perf_counter() - t0) * 1e3)
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        rows.append({"module": name, "ms_mean": float(np.mean(ts)), "ms_p95": float(np.percentile(ts, 95)),
                     "peak_mib_python": peak})

    for kind in ("dcrnn", "lstm"):
        m = NeuralForecaster(fd, kind, device="cpu")
        m.load(experiments.model_path(cfg, kind, 0))
        timed(f"prévision {kind} (1 origine)", lambda t, m=m: m.predict(np.array([t])), cyc)
    sar = Sarima(fd)
    sar.fit()
    timed("prévision sarima (1 origine)", lambda t: sar.predict(np.array([t])), cyc)
    # ACI de pointe (borne de l'agent hybride) : une origine par heure, donc 24 mises a jour par cycle
    q, origins = experiments.scenario_forecast(ds, scenarios.build(ds, "nominal"), "dcrnn", 0)
    y = fd.targets(origins)
    pos = {int(o): i for i, o in enumerate(origins)}
    cal = np.array([pos[o] for o in fd.origins("calib")])
    ui = conformal._level_index(fd.levels, 1 - cfg.risk_level)
    aci = conformal.AdaptiveConformal(conformal.peak_scores(q[cal], y[cal], ui), cfg.risk_level, cfg.aci_gamma)
    A = y.shape[1]

    def aci_cycle(_):
        for _h in range(24):
            aci.update(np.zeros(A), np.ones(A, dtype=bool), aci.current_Q())

    timed("calibration ACI de pointe (24 mises à jour)", aci_cycle, cyc)
    for arm in ("hybrid", "classic", "ai_only"):
        s = orchestrator.run_arm(ds, scenarios.build(ds, "spike"), arm, 0)
        rows.append({"module": f"planification ({arm})", "ms_mean": s["plan_ms_mean"],
                     "ms_p95": float(np.percentile([r["plan_ms"] for r in s["records"]], 95)),
                     "peak_mib_python": float("nan")})
        if arm == "hybrid":
            rows.append({"module": "garde-fou G1 à G5", "ms_mean": s["guard_ms_mean"],
                         "ms_p95": float(np.percentile([r["guard_ms"] for r in s["records"]], 95)),
                         "peak_mib_python": float("nan")})
    df = pd.DataFrame(rows)
    (cfg.results_dir / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.results_dir / "tables" / "overhead.csv", index=False)
    print(df.round(2).to_string(index=False))
    return df


def explain_eval(cfg: Config, n: int = 40) -> dict:
    """Taux de justificatifs du modele de langage acceptes par le gabarit, sur des decisions reelles."""
    from ..explain.explainer import Explainer
    ds = pipeline.load(cfg)
    names = set(ds.topo.arcs) | set(ds.topo.links)
    ex = Explainer(cfg.llm_url, cfg.llm_model, cfg.llm_timeout_s, names)
    result = {"model": cfg.llm_model, "available": ex.available(), "items": []}
    if not result["available"]:
        print("Modèle de langage indisponible : seul le gabarit déterministe est utilisé.")
    else:
        verdicts = []
        for name in ("spike", "failure", "matrix", "nominal"):
            s = orchestrator.run_arm(ds, scenarios.build(ds, name), "hybrid", 0)
            verdicts += [(v, o.overload_arc_hours) for v, o in s["_decisions"]]
        for v, over in verdicts[:n]:
            e = ex.explain(v, over, use_llm=True)
            result["items"].append({"cycle": v.decision.cycle, "verdict": v.status, "accepted": e.accepted,
                                    "reason": e.reason, "latency_s": e.latency_s, "text": e.text})
            print(f"[explain] cycle {v.decision.cycle} accepté={e.accepted} ({e.reason})", flush=True)
        acc = [i["accepted"] for i in result["items"]]
        result["acceptance_rate"] = float(np.mean(acc)) if acc else None
        result["latency_s_mean"] = float(np.mean([i["latency_s"] for i in result["items"]])) if acc else None
    (cfg.results_dir / "explain_eval.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result
