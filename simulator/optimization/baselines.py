"""Deterministic placement baselines, measured by the same event simulator."""

from typing import Iterator

from ..config import Allocation, ModelConfig, Topology, Workload
from ..pipeline import PipelineResult, ReplicaResult, simulate_pipeline, simulate_replicas
from ._placement import compute_service_seconds, layer_capacities, link_service_seconds, split_layers


def _directed_paths(topology: Topology, gpu_ids: tuple[str, ...], limit: int) -> Iterator[tuple[str, ...]]:
    def extend(path: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        yield path
        if len(path) < limit:
            for gpu_id in gpu_ids:
                if gpu_id not in path and topology.link(path[-1], gpu_id) is not None:
                    yield from extend((*path, gpu_id))

    for gpu_id in gpu_ids:
        yield from extend((gpu_id,))


def all_gpus_baseline(topology: Topology, model: ModelConfig, workload: Workload) -> PipelineResult | None:
    """Use the lexicographically first connected order and even layer counts."""
    capacities = layer_capacities(topology, model, workload)
    ids = tuple(sorted(gpu for gpu in capacities if topology.is_available(gpu)))
    if not ids or len(ids) > model.num_layers or not all(capacities[gpu] for gpu in ids):
        return None
    if sum(capacities.values()) < model.num_layers:
        return None
    for order in _directed_paths(topology, ids, len(ids)):
        if len(order) == len(ids):
            layers = split_layers(tuple(capacities[gpu] for gpu in order), (1.0,) * len(ids),
                                   model.num_layers)
            assert layers is not None
            return simulate_pipeline(Allocation(order, layers), topology, model, workload)
    return None


def compute_only_baseline(
    topology: Topology, model: ModelConfig, workload: Workload
) -> PipelineResult | None:
    """Rank usable GPUs by compute and minimize the busiest stage's compute time.

    Candidates are prefixes in ranked order. Directed connectivity is checked
    for feasibility. The score uses one representative microbatch, including
    all its prefill and decode compute.
    """
    capacities = layer_capacities(topology, model, workload)
    batch = min(workload.microbatch_size, workload.total_requests)
    service = {}
    for gpu in topology.gpus:
        if capacities[gpu.id]:
            service[gpu.id] = compute_service_seconds(gpu, workload, batch)
    ranked = sorted(service, key=lambda gpu: (service[gpu], gpu))
    best = None
    best_score = None
    for size in range(1, min(len(ranked), model.num_layers) + 1):
        order = tuple(ranked[:size])
        if size > 1 and topology.link(order[-2], order[-1]) is None:
            break
        times = tuple(service[gpu] for gpu in order)
        layers = split_layers(tuple(capacities[gpu] for gpu in order), times, model.num_layers)
        if layers is None:
            continue
        demands = tuple(seconds * count for seconds, count in zip(times, layers, strict=True))
        score = (max(demands), sum(demands), order)
        if best_score is None or score < best_score:
            best = Allocation(order, layers)
            best_score = score
    return simulate_pipeline(best, topology, model, workload) if best is not None else None


def network_only_baseline(
    topology: Topology, model: ModelConfig, workload: Workload
) -> PipelineResult | None:
    """Choose the multi-GPU path with the smallest worst-link service demand.

    Score links using prefill plus all decode transfers for a representative
    microbatch. Prefer longer paths on ties, then GPU IDs. Use the first
    feasible single GPU if no feasible multi-GPU path exists, since singleton
    placements have no links to compare. Simple path enumeration is intended
    for small topologies.
    """
    capacities = layer_capacities(topology, model, workload)
    ids = tuple(sorted(gpu for gpu, capacity in capacities.items() if capacity))
    batch = min(workload.microbatch_size, workload.total_requests)
    service = {
        (link.source_gpu, link.destination_gpu): link_service_seconds(link, model, workload, batch)
        for link in topology.links
    }
    best = fallback = None
    best_score = None
    for order in _directed_paths(topology, ids, model.num_layers):
        caps = tuple(capacities[gpu] for gpu in order)
        if sum(caps) < model.num_layers:
            continue
        if len(order) == 1:
            if fallback is None:
                fallback = Allocation(order, (model.num_layers,))
            continue
        demand = max(service[pair] for pair in zip(order, order[1:]))
        score = (demand, -len(order), order)
        if best_score is None or score < best_score:
            layers = split_layers(caps, (1.0,) * len(order), model.num_layers)
            assert layers is not None
            best = Allocation(order, layers)
            best_score = score
    selected = best or fallback
    return simulate_pipeline(selected, topology, model, workload) if selected is not None else None


def replicas_baseline(topology: Topology, model: ModelConfig, workload: Workload) -> ReplicaResult | None:
    """Run full-model copies on every GPU that can hold one batch."""
    return simulate_replicas(topology, model, workload)
