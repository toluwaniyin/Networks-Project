"""Topology-aware local search with analytical candidate screening."""

from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations
from time import perf_counter
from typing import Iterator, Literal

from ..config import Allocation, ModelConfig, Topology, Workload
from ..pipeline import PipelineResult, simulate_pipeline
from ._placement import compute_service_seconds, layer_capacities, link_service_seconds, split_layers
from .exhaustive import ExhaustiveResult


@dataclass(frozen=True)
class HeuristicStep:
    allocation: Allocation
    output_tokens_per_second: float
    optimistic_tokens_per_second: float


@dataclass(frozen=True)
class HeuristicResult:
    best: PipelineResult | None
    runtime_seconds: float
    simulations: int
    history: tuple[HeuristicStep, ...]
    stop_reason: Literal["no_seed_found", "no_improvement", "budget"]


def _neighbor_orders(order: tuple[str, ...], gpu_ids: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    unused = tuple(gpu for gpu in gpu_ids if gpu not in order)
    for position in range(len(order) + 1):
        for gpu in unused:
            yield (*order[:position], gpu, *order[position:])

    for source, gpu in enumerate(order):
        shorter = order[:source] + order[source + 1:]
        if shorter:
            yield shorter
        for replacement in unused:
            yield (*order[:source], replacement, *order[source + 1:])
        for destination in range(len(order)):
            if source != destination:
                yield (*shorter[:destination], gpu, *shorter[destination:])

    for left, right in combinations(range(len(order)), 2):
        swapped = list(order)
        swapped[left], swapped[right] = swapped[right], swapped[left]
        yield tuple(swapped)


def topology_aware_search(
    topology: Topology,
    model: ModelConfig,
    workload: Workload,
    *,
    search_budget: int = 100,
    shortlist_size: int = 12,
    seed_beam_width: int = 32,
) -> HeuristicResult:
    """Search by simulated throughput, limiting full simulations to search_budget.

    Screen placements by total service on their busiest compute or link
    resource across the whole workload, including the final partial batch.
    This gives an optimistic throughput estimate because operations on
    different resources can overlap, subject to dependencies and concurrency.

    Start with the best simulated feasible single GPU available within the
    budget. If none fits, use a bounded beam of directed paths ranked by
    capacity and service cost. The beam can miss a feasible placement.
    After each accepted move, simulate at most shortlist_size previously
    untested neighbors. Stop when that shortlist yields no improvement.
    """
    for name, value in (
        ("search_budget", search_budget),
        ("shortlist_size", shortlist_size),
        ("seed_beam_width", seed_beam_width),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    started = perf_counter()
    capacities = layer_capacities(topology, model, workload)
    ids = tuple(sorted(gpu for gpu, capacity in capacities.items() if capacity))
    full_batches, remainder = divmod(workload.total_requests, workload.microbatch_size)
    batch_counts = []
    if full_batches:
        batch_counts.append((workload.microbatch_size, full_batches))
    if remainder:
        batch_counts.append((remainder, 1))

    compute = {
        gpu: sum(
            count * compute_service_seconds(topology.gpu(gpu), workload, size)
            for size, count in batch_counts
        )
        for gpu in ids
    }
    links = {
        (link.source_gpu, link.destination_gpu): sum(
            count * link_service_seconds(link, model, workload, size)
            for size, count in batch_counts
        )
        for link in topology.links
        if capacities[link.source_gpu] and capacities[link.destination_gpu]
    }
    successors: dict[str, list[str]] = {gpu: [] for gpu in ids}
    for source, destination in sorted(links):
        successors[source].append(destination)

    tested: set[Allocation] = set()
    history: list[HeuristicStep] = []
    best: PipelineResult | None = None

    def score(allocation: Allocation) -> tuple[float, float, tuple[str, ...], tuple[int, ...]]:
        order = allocation.gpu_ids
        demands = [compute[gpu] * layers for gpu, layers in zip(order, allocation.layer_counts)]
        demands.extend(links[pair] for pair in zip(order, order[1:]))
        return max(demands), sum(demands), order, allocation.layer_counts

    def balanced(order: tuple[str, ...]) -> Allocation | None:
        if any(pair not in links for pair in zip(order, order[1:])):
            return None
        layers = split_layers(
            tuple(capacities[gpu] for gpu in order),
            tuple(compute[gpu] for gpu in order),
            model.num_layers,
        )
        return Allocation(order, layers) if layers is not None else None

    def seeds() -> list[Allocation]:
        singles = [Allocation((gpu,), (model.num_layers,)) for gpu in ids
                   if capacities[gpu] >= model.num_layers]
        if singles:
            return singles
        if sum(capacities.values()) < model.num_layers:
            return []

        def beam_score(order: tuple[str, ...]) -> tuple[int, float, tuple[str, ...]]:
            capacity = sum(capacities[gpu] for gpu in order)
            demands = [compute[gpu] for gpu in order]
            demands.extend(links[pair] for pair in zip(order, order[1:]))
            return -capacity, max(demands), order

        frontier = nsmallest(seed_beam_width, ((gpu,) for gpu in ids), key=beam_score)
        for _ in range(1, min(len(ids), model.num_layers)):
            partial = []
            feasible = []
            for path in frontier:
                for gpu in successors[path[-1]]:
                    if gpu in path:
                        continue
                    order = (*path, gpu)
                    allocation = balanced(order)
                    if allocation is None:
                        partial.append(order)
                    else:
                        feasible.append(allocation)
            if feasible:
                return nsmallest(shortlist_size, feasible, key=score)
            if not partial:
                break
            frontier = nsmallest(seed_beam_width, partial, key=beam_score)
        return []

    def candidates(current: Allocation) -> Iterator[Allocation]:
        order = current.gpu_ids
        counts = current.layer_counts
        seen_orders = set()
        for neighbor in _neighbor_orders(order, ids):
            if neighbor in seen_orders or len(neighbor) > model.num_layers:
                continue
            seen_orders.add(neighbor)
            allocation = balanced(neighbor)
            if allocation is not None:
                yield allocation
                if set(neighbor) == set(order):
                    layers_by_gpu = dict(zip(order, counts, strict=True))
                    preserved = Allocation(neighbor, tuple(layers_by_gpu[gpu] for gpu in neighbor))
                    if preserved != allocation:
                        yield preserved

        redistributed = balanced(order)
        if redistributed is not None and redistributed != current:
            yield redistributed
        for source, source_count in enumerate(counts):
            if source_count == 1:
                continue
            for target, gpu in enumerate(order):
                if source != target and counts[target] < capacities[gpu]:
                    layers = list(counts)
                    layers[source] -= 1
                    layers[target] += 1
                    move = Allocation(order, tuple(layers))
                    if move != redistributed:
                        yield move

    def measure(placements: list[Allocation]) -> None:
        nonlocal best
        winner = best
        for allocation in placements:
            tested.add(allocation)
            result = simulate_pipeline(allocation, topology, model, workload)
            if winner is None or result.output_tokens_per_second > winner.output_tokens_per_second:
                winner = result
        if winner is not None and winner is not best:
            best = winner
            history.append(HeuristicStep(
                best.allocation,
                best.output_tokens_per_second,
                workload.total_requests * workload.generation_length / score(best.allocation)[0],
            ))

    def result(reason: Literal["no_seed_found", "no_improvement", "budget"]) -> HeuristicResult:
        return HeuristicResult(best, perf_counter() - started, len(tested), tuple(history), reason)

    measure(nsmallest(search_budget, seeds(), key=score))
    if best is None:
        return result("no_seed_found")

    while len(tested) < search_budget:
        previous = best
        remaining = min(shortlist_size, search_budget - len(tested))
        shortlist = nsmallest(
            remaining,
            (candidate for candidate in candidates(best.allocation) if candidate not in tested),
            key=score,
        )
        measure(shortlist)
        if best is previous:
            return result("budget" if len(tested) == search_budget else "no_improvement")
    return result("budget")


def optimality_gap_percent(heuristic: HeuristicResult, exact: ExhaustiveResult) -> float | None:
    """Compare results from the same scenario, requiring a completed exact run."""
    if not exact.completed or exact.best_throughput is None or heuristic.best is None:
        return None
    optimum = exact.best_throughput.output_tokens_per_second
    return 100 * (optimum - heuristic.best.output_tokens_per_second) / optimum
