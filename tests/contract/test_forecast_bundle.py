"""Tests de contrat : forme, ordre et monotonie du ForecastBundle (schema 1.1)."""
import numpy as np
import pandas as pd
import pytest

from capagent.contracts import SCHEMA_VERSION, ForecastBundle

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
H = tuple(range(1, 25))


def _bundle(topo, values=None):
    if values is None:
        base = np.linspace(100, 200, len(LEVELS))
        values = np.broadcast_to(base, (len(topo.arcs), len(H), len(LEVELS))).copy()
    return ForecastBundle(SCHEMA_VERSION, pd.Timestamp("2004-08-20", tz="UTC"), tuple(topo.arcs), H, LEVELS,
                          values, "dcrnn", "aci")


def test_valid_bundle_roundtrip(topo):
    b = _bundle(topo)
    b.validate()
    b2 = ForecastBundle.from_json(b.to_json())
    assert b2.arcs == b.arcs and b2.levels == b.levels and b2.schema_version == "1.1"
    np.testing.assert_allclose(b2.values, b.values)


@pytest.mark.parametrize("mutate, msg", [
    (lambda v: v[:, :12], "forme"),
    (lambda v: v[..., ::-1], "non croissants"),
    (lambda v: np.where(v > 150, np.nan, v), "non finies"),
    (lambda v: v - 1000, "negatives"),
])
def test_invalid_bundles_rejected(topo, mutate, msg):
    bad = _bundle(topo, mutate(_bundle(topo).values.copy()))
    with pytest.raises(ValueError, match=msg):
        bad.validate()
