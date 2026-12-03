"""Interface en ligne de commande : python -m capagent <commande> [options]."""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

DATASETS = ("abilene", "geant")


def _cfg(name: str):
    from .config import Config
    return Config.load(Path("configs") / f"{name}.yaml")


def _datasets(arg: str) -> list[str]:
    return list(DATASETS) if arg == "all" else [arg]


def cmd_prepare(a):
    from .data import pipeline
    for name in _datasets(a.dataset):
        t0 = time.perf_counter()
        ds = pipeline.prepare(_cfg(name), force=a.force)
        meta = json.loads((ds.cfg.processed_dir / "meta.json").read_text())
        print(f"{name} : {meta['n_hours']} heures, {len(ds.topo.arcs)} arcs, {len(ds.topo.od_pairs)} couples OD, "
              f"facteur d'échelle {meta['scale']:.3f}, {meta['missing_hours']} heures incomplètes "
              f"({time.perf_counter() - t0:.0f} s)")
        for block, (d0, d1) in meta["block_dates"].items():
            print(f"  {block:6s} {d0[:16]} -> {d1[:16]}")


def cmd_train(a):
    from .agent import experiments
    from .data import pipeline
    for name in _datasets(a.dataset):
        ds = pipeline.load(_cfg(name))
        models = a.models or experiments.ALL_MODELS
        seeds = tuple(a.seeds) if a.seeds else None
        experiments.train_all(ds, models, seeds, force=a.force)


def cmd_evaluate(a):
    from .evaluation import forecast_eval
    for name in _datasets(a.dataset):
        forecast_eval.run(_cfg(name))


def cmd_campaign(a):
    from .evaluation import campaign
    for name in _datasets(a.dataset):
        campaign.run(_cfg(name), scenario_names=a.scenarios, arms=a.arms, seeds=a.seeds)


def cmd_frontier(a):
    from .evaluation import campaign
    for name in _datasets(a.dataset):
        campaign.frontier(_cfg(name))


def cmd_figures(a):
    from .evaluation import figures
    figures.make_all([_cfg(n) for n in DATASETS if (Path("results") / n).exists()])


def cmd_overhead(a):
    from .evaluation import campaign
    campaign.overhead(_cfg(a.dataset))


def cmd_demo(a):
    from .agent import orchestrator
    from .data import pipeline, scenarios
    from .explain.explainer import Explainer
    cfg = _cfg(a.dataset)
    ds = pipeline.load(cfg)
    sc = scenarios.build(ds, a.scenario)
    names = set(ds.topo.arcs) | set(ds.topo.links)
    ex = Explainer(cfg.llm_url, cfg.llm_model, cfg.llm_timeout_s, names)
    use_llm = a.llm and ex.available()
    print(f"Jeu {a.dataset}, scénario {sc.describe()}, bras {a.arm}, graine {a.seed}"
          f"{', explications par ' + cfg.llm_model if use_llm else ', explications par gabarit'}")

    def explain(verdict, outcome, rec):
        if a.explain:
            e = ex.explain(verdict, outcome.overload_arc_hours, use_llm=use_llm)
            print(f"    [{e.source}] {e.text}")

    s = orchestrator.run_arm(ds, sc, a.arm, a.seed, explainer=explain, verbose=True)
    print(f"Bilan : {s['overload_arc_hours']} arc-heures en dépassement, coût {s['cost']:.0f}, "
          f"{s['modules']} module(s), {s['reroute_cycles']} cycle(s) avec reroutage, "
          f"{s['fallbacks']} repli(s), {s['clips']} écrêtage(s)")


def cmd_explain_eval(a):
    from .evaluation import campaign
    campaign.explain_eval(_cfg(a.dataset), a.n)


def cmd_all(a):
    for f, extra in ((cmd_prepare, {}), (cmd_train, {"models": None, "seeds": None}), (cmd_evaluate, {}),
                     (cmd_campaign, {"scenarios": None, "arms": None, "seeds": None}), (cmd_frontier, {})):
        f(argparse.Namespace(dataset="all", force=False, **extra))
    cmd_overhead(argparse.Namespace(dataset="abilene"))
    cmd_figures(argparse.Namespace())


def main(argv=None):
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(prog="capagent", description="Agent hybride de planification de capacité")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare", help="télécharger et préparer les données SNDlib")
    s.add_argument("--dataset", default="all")
    s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_prepare)
    s = sub.add_parser("train", help="entraîner les prévisionnistes")
    s.add_argument("--dataset", default="abilene")
    s.add_argument("--models", nargs="*")
    s.add_argument("--seeds", nargs="*", type=int)
    s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_train)
    s = sub.add_parser("evaluate", help="métriques de prévision et de calibration")
    s.add_argument("--dataset", default="abilene")
    s.set_defaults(f=cmd_evaluate)
    s = sub.add_parser("campaign", help="ablation à trois bras et scénarios de décalage")
    s.add_argument("--dataset", default="abilene")
    s.add_argument("--scenarios", nargs="*")
    s.add_argument("--arms", nargs="*")
    s.add_argument("--seeds", nargs="*", type=int)
    s.set_defaults(f=cmd_campaign)
    s = sub.add_parser("frontier", help="frontière coût/risque")
    s.add_argument("--dataset", default="abilene")
    s.set_defaults(f=cmd_frontier)
    s = sub.add_parser("overhead", help="surcoût de chaque module par cycle")
    s.add_argument("--dataset", default="abilene")
    s.set_defaults(f=cmd_overhead)
    s = sub.add_parser("figures", help="figures et tableaux du rapport")
    s.set_defaults(f=cmd_figures)
    s = sub.add_parser("demo", help="dérouler les cycles de décision d'un bras, avec explications")
    s.add_argument("--dataset", default="abilene")
    s.add_argument("--scenario", default="spike", choices=["nominal", "spike", "failure", "matrix"])
    s.add_argument("--arm", default="hybrid")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--explain", action="store_true")
    s.add_argument("--llm", action="store_true", help="utiliser le modèle de langage local (Ollama)")
    s.set_defaults(f=cmd_demo)
    s = sub.add_parser("explain-eval", help="taux d'acceptation des justificatifs du modèle de langage")
    s.add_argument("--dataset", default="abilene")
    s.add_argument("--n", type=int, default=40)
    s.set_defaults(f=cmd_explain_eval)
    s = sub.add_parser("all", help="toute la chaîne, des données aux figures")
    s.set_defaults(f=cmd_all)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
