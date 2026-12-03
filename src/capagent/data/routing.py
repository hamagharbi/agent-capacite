"""Topologie orientee, routage ECMP sur la longueur geographique et chemins de detour."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .sndlib import Network


def haversine_km(p: tuple[float, float], q: tuple[float, float]) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (*p, *q))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


@dataclass
class Topology:
    """Graphe oriente : chaque lien physique porte deux arcs "A>B" et "B>A"."""

    network: Network
    nodes: list[str]
    arcs: list[str]
    arc_link: list[str]                 # lien physique de chaque arc
    links: list[str]
    length_km: dict[str, float]         # par lien
    od_pairs: list[str]                 # couples "S>D", meme ordre que les colonnes de demande
    failed_links: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_network(cls, net: Network) -> "Topology":
        nodes = sorted(net.nodes)
        arcs, arc_link, length = [], [], {}
        for link in net.links:
            length[link.id] = max(1.0, haversine_km(net.nodes[link.a], net.nodes[link.b]))
            arcs += [f"{link.a}>{link.b}", f"{link.b}>{link.a}"]
            arc_link += [link.id, link.id]
        od = [f"{s}>{d}" for s in nodes for d in nodes if s != d]
        return cls(net, nodes, arcs, arc_link, [l.id for l in net.links], length, od)

    @property
    def arc_index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(self.arcs)}

    def arc_length(self, arc: str) -> float:
        return self.length_km[self.arc_link[self.arc_index[arc]]]

    def graph(self, without: frozenset[str] = frozenset()) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for arc, link in zip(self.arcs, self.arc_link):
            if link in without or link in self.failed_links:
                continue
            u, v = arc.split(">")
            g.add_edge(u, v, weight=self.length_km[link], arc=arc)
        return g

    def routing_matrix(self) -> np.ndarray:
        """Matrice R [arc, couple OD] : fraction de la demande qui traverse l'arc (partage ECMP)."""
        g = self.graph()
        idx = self.arc_index
        R = np.zeros((len(self.arcs), len(self.od_pairs)))
        for k, od in enumerate(self.od_pairs):
            s, d = od.split(">")
            try:
                paths = list(nx.all_shortest_paths(g, s, d, weight="weight"))
            except nx.NetworkXNoPath:
                continue  # demande perdue (graphe deconnecte apres panne)
            share = 1.0 / len(paths)
            for p in paths:
                for u, v in itertools.pairwise(p):
                    R[idx[f"{u}>{v}"], k] += share
        return R

    def detours(self, k: int = 3) -> dict[str, list[tuple[list[str], float]]]:
        """Pour chaque arc u>v, jusqu'a k chemins u->v qui n'empruntent pas le lien de l'arc.

        Retourne {arc: [(liste d'arcs du detour, allongement en km), ...]}.
        """
        out = {}
        for arc, link in zip(self.arcs, self.arc_link):
            if link in self.failed_links:
                out[arc] = []
                continue
            u, v = arc.split(">")
            g = self.graph(without=frozenset({link}))
            paths = []
            try:
                for p in itertools.islice(nx.shortest_simple_paths(g, u, v, weight="weight"), k):
                    arcs = [f"{a}>{b}" for a, b in itertools.pairwise(p)]
                    extra = sum(self.arc_length(a) for a in arcs) - self.length_km[link]
                    paths.append((arcs, max(0.0, extra)))
            except nx.NetworkXNoPath:
                pass
            out[arc] = paths
        return out

    def with_failure(self, link: str) -> "Topology":
        return Topology(self.network, self.nodes, self.arcs, self.arc_link, self.links,
                        self.length_km, self.od_pairs, self.failed_links | {link})

    def line_graph_adjacency(self, max_hops: int = 2, sigma: float = 1.0) -> np.ndarray:
        """Adjacence ponderee du graphe des arcs : W_ab = exp(-dist^2 / sigma^2), nulle au-dela de max_hops.

        Deux arcs sont voisins quand l'extremite du premier est l'origine du second.
        """
        n = len(self.arcs)
        lg = nx.DiGraph()
        lg.add_nodes_from(range(n))
        for i, a in enumerate(self.arcs):
            for j, b in enumerate(self.arcs):
                if i != j and a.split(">")[1] == b.split(">")[0] and b.split(">")[1] != a.split(">")[0]:
                    lg.add_edge(i, j)
        W = np.zeros((n, n))
        for i, dist in nx.all_pairs_shortest_path_length(lg, cutoff=max_hops):
            for j, d in dist.items():
                W[i, j] = math.exp(-(d ** 2) / sigma ** 2)
        return W
