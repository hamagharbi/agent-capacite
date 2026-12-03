import numpy as np


def test_abilene_network_shape(net, topo):
    assert len(net.nodes) == 12
    assert len(net.links) == 15
    assert len(topo.arcs) == 30
    assert len(topo.od_pairs) == 132


def test_capacities_from_file(net):
    assert sorted({l.capacity for l in net.links}) == [2480.0, 9920.0]


def test_routing_matrix_routes_every_od(topo):
    R = topo.routing_matrix()
    assert R.shape == (len(topo.arcs), len(topo.od_pairs))
    assert np.all(R.sum(axis=0) >= 1 - 1e-9)        # chaque couple OD traverse au moins un arc
    assert R.min() >= 0 and R.max() <= 1 + 1e-9     # fractions ECMP


def test_failure_keeps_ods_routable(topo):
    t2 = topo.with_failure("IPLSng_KSCYng")
    R = t2.routing_matrix()
    dead = [i for i, l in enumerate(t2.arc_link) if l == "IPLSng_KSCYng"]
    assert np.allclose(R[dead], 0)
    assert np.all(R.sum(axis=0) >= 1 - 1e-9)
