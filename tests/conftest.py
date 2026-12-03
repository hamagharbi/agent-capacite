"""Fixtures partagees : topologie Abilene lue depuis le fichier SNDlib versionne dans data/raw."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capagent.config import Config  # noqa: E402
from capagent.contracts import NetworkState  # noqa: E402
from capagent.data import sndlib  # noqa: E402
from capagent.data.routing import Topology  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config.load(ROOT / "configs" / "abilene.yaml")


@pytest.fixture(scope="session")
def net():
    return sndlib.parse_network(ROOT / "data" / "raw" / "abilene-network.txt", "abilene")


@pytest.fixture(scope="session")
def topo(net):
    return Topology.from_network(net)


@pytest.fixture()
def state(net, topo):
    cap = np.array([l.capacity for l in net.links])
    return NetworkState(cap, np.zeros(len(cap), dtype=int), frozenset(), 0.0, np.zeros(len(topo.arcs)))


@pytest.fixture(scope="session")
def module_cost(net):
    return np.array([l.module_cost for l in net.links])
