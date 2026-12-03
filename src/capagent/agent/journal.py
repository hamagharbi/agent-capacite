"""Journal des experiences dans DuckDB (schema physique du rapport de conception, section 4.12)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb

SCHEMA = """
CREATE TABLE IF NOT EXISTS experience (id_exp VARCHAR PRIMARY KEY, jeu VARCHAR, bras VARCHAR,
    configuration JSON, graine INTEGER, scenario VARCHAR, debut TIMESTAMP);
CREATE TABLE IF NOT EXISTS decision (id_dec VARCHAR PRIMARY KEY, id_exp VARCHAR REFERENCES experience,
    cycle INTEGER, emission TIMESTAMP, statut_solveur VARCHAR, cout DOUBLE, politique VARCHAR, verdict VARCHAR);
CREATE TABLE IF NOT EXISTS extension (id_dec VARCHAR REFERENCES decision, id_lien VARCHAR,
    nb_modules INTEGER, PRIMARY KEY (id_dec, id_lien));
CREATE TABLE IF NOT EXISTS reroutage (id_dec VARCHAR REFERENCES decision, id_arc VARCHAR,
    chemin VARCHAR, volume_mbps DOUBLE);
CREATE TABLE IF NOT EXISTS verdict_regle (id_dec VARCHAR REFERENCES decision, regle VARCHAR,
    respectee BOOLEAN, detail VARCHAR);
CREATE TABLE IF NOT EXISTS metrique (id_exp VARCHAR REFERENCES experience, nom VARCHAR, valeur DOUBLE);
"""

METRICS = ("overload_arc_hours", "overload_volume", "congestion_arc_hours", "cost", "modules",
           "reroute_cycles", "fallbacks", "clips", "plan_ms_mean", "guard_ms_mean")


class RunLogger:
    def __init__(self, path: str | Path = "results/journal.duckdb"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute(SCHEMA)

    def log_run(self, summary: dict, config: dict) -> str:
        id_exp = uuid.uuid4().hex[:12]
        self.con.execute("INSERT INTO experience VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [id_exp, summary["dataset"], summary["arm"], json.dumps(config, default=str),
                          summary["seed"], summary["scenario"], datetime.now(timezone.utc)])
        for verdict, _ in summary.get("_decisions", []):
            d = verdict.decision
            id_dec = uuid.uuid4().hex[:12]
            self.con.execute("INSERT INTO decision VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             [id_dec, id_exp, d.cycle, d.issue_time.to_pydatetime(), d.solver_status,
                              d.cost, d.policy, verdict.status])
            for link, n in d.extensions.items():
                self.con.execute("INSERT INTO extension VALUES (?, ?, ?)", [id_dec, link, n])
            for r in d.reroutes:
                self.con.execute("INSERT INTO reroutage VALUES (?, ?, ?, ?)",
                                 [id_dec, r.arc, " ".join(r.path), r.volume_mbps])
            for r in verdict.results:
                self.con.execute("INSERT INTO verdict_regle VALUES (?, ?, ?, ?)",
                                 [id_dec, r.rule, r.passed, r.detail])
        for name in METRICS:
            self.con.execute("INSERT INTO metrique VALUES (?, ?, ?)", [id_exp, name, float(summary[name])])
        return id_exp

    def close(self) -> None:
        self.con.close()
