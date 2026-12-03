"""Deterministic placement baselines, measured by the same event simulator."""

from heapq import heapify, heappop, heappush
from typing import Iterator

from ..config import Allocation, ModelConfig, Topology, Workload
from ..costs import (
    decode_activation_bytes,
    decode_compute_time,
    gpu_memory_bytes,
    prefill_activation_bytes,
    prefill_compute_time,
)
from ..pipeline import PipelineResult, ReplicaResult, simulate_pipeline, simulate_replicas


def _layer_capacities(topology: Topology, model: ModelConfig, workload: Workload) -> dict[str, int]:
    capacities = {}
    for gpu in topology.gpus:
        low, high = 0, model.num_layers
        while low < high:
            middle = (low + high + 1) // 2
            if gpu_memory_bytes(gpu, model, workload, middle) <= gpu.memory_capacity_bytes:
                low = middle
            else:
                high = middle - 1
        capacities[gpu.id] = low
    return capacities


def _split_layers(
    capacities: tuple[int, ...], per_layer_seconds: tuple[float, ...], total_layers: int
) -> tuple[int, ...] | None:
    """Assign at least one layer per GPU, minimizing maximum stage service."""
    if min(capacities) == 0 or not len(capacities) <= total_layers <= sum(capacities):
        return None
    layers = [1] * len(capacities)
    available = [
        (2 * seconds, index)
        for index, seconds in enumerate(per_layer_seconds)
        if capacities[index] > 1
    ]
    heapify(available)
    for _ in range(total_layers - len(capacities)):
        _, index = heappop(available)
        layers[index] += 1
        if layers[index] < capacities[index]:
            heappush(available, ((layers[index] + 1) * per_layer_seconds[index], index))
    return tuple(layers)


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
    capacities = _layer_capacities(topology, model, workload)
    ids = tuple(sorted(capacities))
    if not ids or len(ids) > model.num_layers or not all(capacities.values()):
        return None
    if sum(capacities.values()) < model.num_layers:
        return None
    for order in _directed_paths(topology, ids, len(ids)):
        if len(order) == len(ids):
            layers = _split_layers(tuple(capacities[gpu] for gpu in order), (1.0,) * len(ids),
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
    capacities = _layer_capacities(topology, model, workload)
    batch = min(workload.microbatch_size, workload.total_requests)
    service = {}
    for gpu in topology.gpus:
        if capacities[gpu.id]:
            service[gpu.id] = prefill_compute_time(gpu, batch, workload.prompt_length, 1).seconds + sum(
                decode_compute_time(gpu, batch, workload.prompt_length + token, 1).seconds
                for token in range(1, workload.generation_length)
            )
    ranked = sorted(service, key=lambda gpu: (service[gpu], gpu))
    best = None
    best_score = None
    for size in range(1, min(len(ranked), model.num_layers) + 1):
        order = tuple(ranked[:size])
        if size > 1 and topology.link(order[-2], order[-1]) is None:
            break
        times = tuple(service[gpu] for gpu in order)
        layers = _split_layers(tuple(capacities[gpu] for gpu in order), times, model.num_layers)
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
    capacities = _layer_capacities(topology, model, workload)
    ids = tuple(sorted(gpu for gpu, capacity in capacities.items() if capacity))
    batch = min(workload.microbatch_size, workload.total_requests)
    prefill = prefill_activation_bytes(model, batch, workload.prompt_length)
    decode = decode_activation_bytes(model, batch)
    service = {
        (link.source_gpu, link.destination_gpu): link.transfer_seconds(prefill)
        + (workload.generation_length - 1) * link.transfer_seconds(decode)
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
            layers = _split_layers(caps, (1.0,) * len(order), model.num_layers)
            assert layers is not None
            best = Allocation(order, layers)
            best_score = score
    selected = best or fallback
    return simulate_pipeline(selected, topology, model, workload) if selected is not None else None


def replicas_baseline(topology: Topology, model: ModelConfig, workload: Workload) -> ReplicaResult | None:
    """Run full-model copies on every GPU that can hold one batch."""
    return simulate_replicas(topology, model, workload)
