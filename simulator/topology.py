"""Directed physical links and deterministic, congestion-independent Clos routing."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

from .config import GPU, NetworkLink, Topology

Edge = tuple[str, str]


@dataclass(frozen=True)
class PhysicalLink:
    capacity: float
    latency: float
    background: float = 0.0

    def __post_init__(self):
        if not isfinite(self.capacity) or self.capacity <= 0:
            raise ValueError("Capacity must be finite and positive")
        if not isfinite(self.latency) or self.latency < 0 or not 0 <= self.background < 1:
            raise ValueError("Invalid propagation latency or background utilization")

    @property
    def residual(self) -> float:
        return self.capacity * (1 - self.background)


def clos(gpus: tuple[GPU, ...], *, racks: int = 3, spines: int = 2,
         access_bps: float = 200e9, uplink_bps: float = 100e9,
         access_latency: float = 2e-6, uplink_latency: float = 5e-6,
         background: float = 0, overrides: Mapping[Edge, float] | None = None,
         available: frozenset[str] | None = None) -> Topology:
    """Assign GPUs to racks in input order, eight per rack.

    Unordered rack pair (i,j) uses spine (i+j) modulo spine count in both
    directions. Each physical cable has independent full-duplex directions.
    """
    if racks < 1 or spines < 1 or not 0 < len(gpus) <= racks * 8:
        raise ValueError("Invalid Clos dimensions")
    rack = {gpu.id: i // 8 for i, gpu in enumerate(gpus)}
    physical = {}
    overrides = overrides or {}

    def attach(left, right, capacity, latency):
        for edge in ((left, right), (right, left)):
            physical[edge] = PhysicalLink(capacity, latency, overrides.get(edge, background))

    for gpu, i in rack.items():
        attach(gpu, f"tor:{i}", access_bps, access_latency)
    for i in range(racks):
        for spine in range(spines):
            attach(f"tor:{i}", f"spine:{spine}", uplink_bps, uplink_latency)
    if overrides.keys() - physical.keys():
        raise ValueError("Override names a nonexistent physical link")

    paths, links = {}, []
    for source, i in rack.items():
        for destination, j in rack.items():
            if source == destination:
                continue
            nodes = (source, f"tor:{i}")
            if i != j:
                nodes += (f"spine:{(i + j) % spines}", f"tor:{j}")
            nodes += (destination,)
            path = tuple(zip(nodes, nodes[1:]))
            paths[source, destination] = path
            links.append(NetworkLink(source, destination,
                                     min(physical[edge].residual for edge in path),
                                     sum(physical[edge].latency for edge in path)))
    return Topology(gpus, tuple(links), available, physical, paths, rack)
