"""Explication des decisions (module optionnel, hors de la boucle de decision).

Un modele de langage local (Ollama) redige un justificatif a partir de la decision au format JSON.
Le texte n'est publie que s'il passe un gabarit de verification : chaque nombre cite doit exister
dans la decision (a l'arrondi pres) et chaque lien ou arc cite doit exister dans la topologie.
Sinon, ou si le modele est indisponible, un texte deterministe est produit a partir des memes champs.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass

from ..contracts import GuardVerdict

_NUM = re.compile(r"(?<![\w.])-?\d+(?:[  ]\d{3})*(?:[.,]\d+)?")
_NAME = re.compile(r"\b[\w.]+_[\w.]+\b|\b[\w.]+>[\w.]+\b")


@dataclass
class Explanation:
    text: str
    source: str            # "llm" ou "gabarit"
    accepted: bool         # le texte du modele a passe la verification
    reason: str
    latency_s: float


def decision_facts(verdict: GuardVerdict, overloads: int | None = None) -> dict:
    d = verdict.decision
    facts = {
        "cycle": d.cycle,
        "date": str(d.issue_time.date()),
        "verdict": verdict.status,
        "politique": d.policy,
        "extensions": d.extensions,
        "modules_total": sum(d.extensions.values()),
        "cout": round(d.cost),
        "reroutages": [{"arc": r.arc, "detour": list(r.path), "volume_mbps": round(r.volume_mbps)}
                       for r in d.reroutes],
        "regles_non_respectees": [r.rule for r in verdict.results if not r.passed],
    }
    if overloads is not None:
        facts["depassements_arc_heures"] = overloads
    return facts


def template_text(f: dict) -> str:
    parts = [f"Cycle {f['cycle']} ({f['date']}) : verdict {f['verdict']}, politique {f['politique']}."]
    if f["extensions"]:
        ext = ", ".join(f"{n} module(s) sur {l}" for l, n in f["extensions"].items())
        parts.append(f"Extensions : {ext}, pour un coût de {f['cout']}.")
    else:
        parts.append("Aucune extension de capacité.")
    if f["reroutages"]:
        rr = "; ".join(f"{r['volume_mbps']} Mbit/s de {r['arc']} vers {' puis '.join(r['detour'])}"
                       for r in f["reroutages"])
        parts.append(f"Reroutages : {rr}.")
    if f["regles_non_respectees"]:
        parts.append(f"Règles déclenchées : {', '.join(f['regles_non_respectees'])}.")
    return " ".join(parts)


def _numbers(obj) -> set[float]:
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out |= _numbers(v)
            out |= _numbers(k) if isinstance(k, str) else set()
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            try:
                out.add(float(m.replace(" ", "").replace(" ", "").replace(",", ".")))
            except ValueError:
                pass
    return out


def check_text(text: str, facts: dict, known_names: set[str]) -> tuple[bool, str]:
    """Gabarit : nombres et noms cites doivent exister dans la decision ou la topologie."""
    allowed = _numbers(facts)
    for m in _NUM.findall(text):
        v = float(m.replace(" ", "").replace(" ", "").replace(",", "."))
        if not any(abs(v - a) <= max(1.0, 0.01 * abs(a)) for a in allowed):
            return False, f"nombre non justifie : {m}"
    for name in _NAME.findall(text):
        if name not in known_names:
            return False, f"nom inconnu : {name}"
    return True, "ok"


class Explainer:
    def __init__(self, url: str, model: str, timeout_s: float, known_names: set[str]):
        self.url, self.model, self.timeout = url, model, timeout_s
        self.known = known_names

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=2) as r:
                tags = json.loads(r.read())
            return any(m.get("name", "").startswith(self.model.split(":")[0]) for m in tags.get("models", []))
        except Exception:
            return False

    def _ask(self, facts: dict) -> str:
        prompt = (
            "Tu es l'assistant d'un operateur reseau. Redige en francais, en 2 ou 3 phrases, le "
            "justificatif de la decision de planification suivante. Cite uniquement des nombres et "
            "des noms de liens presents dans le JSON, sans en inventer ni en calculer de nouveaux.\n"
            f"JSON : {json.dumps(facts, ensure_ascii=False)}"
        )
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.2, "seed": 0}}).encode()
        req = urllib.request.Request(f"{self.url}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"].strip()

    def explain(self, verdict: GuardVerdict, overloads: int | None = None, use_llm: bool = True) -> Explanation:
        facts = decision_facts(verdict, overloads)
        t0 = time.perf_counter()
        if use_llm:
            try:
                text = self._ask(facts)
                ok, why = check_text(text, facts, self.known)
                if ok:
                    return Explanation(text, "llm", True, why, time.perf_counter() - t0)
                return Explanation(template_text(facts), "gabarit", False, why, time.perf_counter() - t0)
            except Exception as exc:
                return Explanation(template_text(facts), "gabarit", False, f"modele indisponible ({exc})",
                                   time.perf_counter() - t0)
        return Explanation(template_text(facts), "gabarit", False, "modele desactive", time.perf_counter() - t0)
