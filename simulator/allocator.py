"""Placement over empirical request pairs using a bottleneck-service surrogate."""

from copy import copy
from dataclasses import dataclass, replace
from functools import cache
from heapq import heapify, heappop, heappush
from itertools import combinations, islice, permutations
from statistics import mean
from time import perf_counter
from typing import Iterator

import numpy as np

from .config import Allocation, ModelConfig, Topology
from .costs import gpu_memory_bytes
from .profiles import TokenComputeProfile, estimate_batch
from .workloads import memory_envelope


def layer_capacities(topology: Topology, model: ModelConfig, memory: tuple[int, int]) -> dict[str, int]:
    capacities = {}
    for gpu in topology.gpus:
        if not topology.is_available(gpu.id):
            capacities[gpu.id] = 0
            continue
        low, high = 0, model.num_layers
        while low < high:
            middle = (low + high + 1) // 2
            if gpu_memory_bytes(gpu, model, memory, middle) <= gpu.memory_capacity_bytes:
                low = middle
            else:
                high = middle - 1
        capacities[gpu.id] = low
    return capacities


def split_layers(
    capacities: tuple[int, ...], per_layer_seconds: tuple[float, ...], total_layers: int
) -> tuple[int, ...] | None:
    """Assign at least one layer per GPU, minimizing maximum stage service."""
    if not len(capacities) <= total_layers <= sum(capacities) or min(capacities) == 0:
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


def split_layers_fill(
    capacities: tuple[int, ...], per_layer_seconds: tuple[float, ...], total_layers: int,
    fixed_path_seconds: float, fixed_bottleneck_seconds: float, in_flight: int,
) -> tuple[int, ...] | None:
    """Split layers to minimize max(busiest stage, boundary floor, path / in_flight).

    The path term is the pipeline's total service per request divided by the
    number of groups that can be in flight. For a stage cap T, the cheapest
    split with every stage at or below T gives each GPU one layer and fills
    the fastest GPUs first, so trying every distinct T is optimal.
    """
    k = len(capacities)
    if not k <= total_layers <= sum(capacities) or min(capacities) == 0:
        return None
    caps = np.asarray(capacities)
    cost = np.asarray(per_layer_seconds, dtype=float)
    thresholds = np.unique(np.concatenate(
        [cost[i] * np.arange(1, caps[i] + 1) for i in range(k)]))
    limits = np.minimum(caps, np.floor(thresholds[:, None] / cost + 1e-9)).astype(int)
    feasible = (limits.min(axis=1) >= 1) & (limits.sum(axis=1) >= total_layers)
    limits = limits[feasible]
    # Fill extra layers in order of speed, each GPU up to its limit.
    order = np.argsort(cost, kind="stable")
    room = limits[:, order] - 1
    before = np.cumsum(room, axis=1) - room
    take = np.clip(total_layers - k - before, 0, room)
    layers = np.empty_like(take)
    layers[:, order] = take + 1
    load = layers * cost
    path = load.sum(axis=1) + fixed_path_seconds
    value = np.maximum(np.maximum(load.max(axis=1), fixed_bottleneck_seconds), path / in_flight)
    return tuple(int(n) for n in layers[int(np.argmin(value))])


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


class PlacementProblem:
    """Precompute per-request service for stage, boundary and physical-link scoring."""

    def __init__(self, topology: Topology, model: ModelConfig, pairs, concurrency: int,
                 *, batch_size: int = 1, batch_pairs=None, fill_aware: bool = False):
        if batch_size not in (1, 2, 4, 8) or batch_size > concurrency:
            raise ValueError("Batch size must be 1, 2, 4 or 8 and fit the admission limit")
        self.batch_size = batch_size
        # Optional pipeline-fill term: a request's path service divided by the
        # number of fixed-size groups the admission limit allows in flight.
        self.fill_aware = fill_aware
        self.in_flight = max(1, concurrency // batch_size)
        batch_pairs = pairs if batch_pairs is None else tuple(batch_pairs)
        groups = tuple(batch_pairs[i:i + batch_size]
                       for i in range(0, len(batch_pairs), batch_size))
        passes = mean(max(g for _, g in group) for group in groups)
        requests_per_group = mean(map(len, groups))
        self.topology = topology
        self.model = model
        self.capacities = layer_capacities(topology, model, memory_envelope(pairs, concurrency))
        self.ids = tuple(sorted(g for g, cap in self.capacities.items() if cap))
        self.compute = {}
        # Reuse the workload estimate for GPUs sharing the same profile objects.
        by_profile = {}
        for gpu in self.ids:
            hw = topology.gpu(gpu)
            key = id(hw.prefill_profile), id(hw.decode_profile)
            if key not in by_profile:
                prefill = hw.prefill_profile
                decode = hw.decode_profile
                prefill_time = cache(lambda p: prefill.estimate(1, p, 1).seconds)
                if batch_size > 1:
                    @cache
                    def batch_time(is_decode, contexts):
                        profile = decode if is_decode else prefill
                        return estimate_batch(profile, contexts, 1, decode=is_decode).seconds

                    by_profile[key] = mean(
                        batch_time(False, tuple(p for p, _ in group))
                        + sum(batch_time(True, tuple(p + i for p, g in group if g > i))
                              for i in range(1, max(g for _, g in group)))
                        for group in groups
                    ) / requests_per_group
                elif isinstance(decode, TokenComputeProfile):
                    step = decode.estimate(1, 1, 1).seconds
                    by_profile[key] = mean(prefill_time(p) + (g - 1) * step for p, g in batch_pairs)
                else:
                    step_time = cache(lambda c: decode.estimate(1, c, 1).seconds)
                    by_profile[key] = mean(prefill_time(p) + sum(step_time(p + i) for i in range(1, g))
                                           for p, g in batch_pairs)
            self.compute[gpu] = by_profile[key]
        payload_bits = 8 * model.hidden_dimension * model.bytes_per_activation * mean(
            p + g - 1 for p, g in batch_pairs
        )
        passes /= requests_per_group
        self.serialization = {}
        self.links = {}
        for link in topology.links:
            source, destination = boundary = link.source_gpu, link.destination_gpu
            if self.capacities[source] and self.capacities[destination]:
                serialization = payload_bits / link.bandwidth_bits_per_second
                self.serialization[boundary] = serialization
                self.links[boundary] = serialization + passes * link.latency_seconds

    def without(self, gpu: str) -> "PlacementProblem":
        """The same problem after ``gpu`` becomes unavailable.

        Per-GPU compute and the remaining boundary demands are unchanged, so
        nothing is recomputed.
        """
        reduced = copy(self)
        reduced.ids = tuple(g for g in self.ids if g != gpu)
        reduced.capacities = {**self.capacities, gpu: 0}
        reduced.links = {edge: v for edge, v in self.links.items() if gpu not in edge}
        reduced.serialization = {edge: v for edge, v in self.serialization.items() if gpu not in edge}
        available = self.topology.available_gpu_ids or frozenset(g.id for g in self.topology.gpus)
        reduced.topology = replace(self.topology, available_gpu_ids=available - {gpu})
        return reduced

    def balanced(self, order, *, even=False):
        if any(pair not in self.links for pair in zip(order, order[1:])):
            return None
        caps = tuple(self.capacities[g] for g in order)
        per_layer = tuple(1.0 if even else self.compute[g] for g in order)
        if self.fill_aware and not even:
            boundaries = [self.links[p] for p in zip(order, order[1:])]
            layers = split_layers_fill(caps, per_layer, self.model.num_layers, sum(boundaries),
                                       max(boundaries, default=0.), self.in_flight)
        else:
            layers = split_layers(caps, per_layer, self.model.num_layers)
        return Allocation(order, layers) if layers is not None else None

    def score(self, allocation, *, physical=False):
        stage = max(self.compute[g] * n for g, n in
                    zip(allocation.gpu_ids, allocation.layer_counts, strict=True))
        order = allocation.gpu_ids
        boundaries = tuple(zip(order, order[1:]))
        logical = max((self.links[p] for p in boundaries), default=0)
        if self.fill_aware:
            path = (sum(self.compute[g] * n for g, n in
                        zip(allocation.gpu_ids, allocation.layer_counts))
                    + sum(self.links[p] for p in boundaries))
            logical = max(logical, path / self.in_flight)
        if not physical:
            return max(stage, logical)
        # A circuit occupies every directed edge at the logical path rate.
        demand = {}
        for boundary in boundaries:
            for edge in self.topology.physical_paths.get(boundary, (boundary,)):
                demand[edge] = demand.get(edge, 0.) + self.serialization[boundary]
        return max(stage, logical, max(demand.values(), default=0))


@dataclass(frozen=True)
class Search:
    allocation: Allocation | None
    inspected: int
    status: str
    runtime: float


def dynamic_program(problem: PlacementProblem, *, timeout: float = 1,
                    table: dict | None = None) -> Search:
    """Exact minimax surrogate when complete, with best feasible incumbent.

    For (subset,last), keep only the order minimizing worst boundary service.
    Stage minimax depends on the subset alone and is solved by split_layers.
    Appending an edge is monotone in the retained boundary maximum.
    If ``table`` is given, it records the best scored placement per GPU set,
    which ``dp_lookup`` reuses after GPUs leave.
    """
    start = perf_counter()
    ids = problem.ids
    n = len(ids)
    best = None
    best_score = float("inf")
    inspected = 0
    frontier = {(1 << i, i): (0., (g,)) for i, g in enumerate(ids)}
    for _ in range(min(n, problem.model.num_layers)):
        following = {}
        for (mask, last), (network, order) in frontier.items():
            if perf_counter() - start >= timeout:
                return Search(best, inspected, "timeout", perf_counter() - start)
            inspected += 1
            allocation = problem.balanced(order)
            if allocation is not None:
                value = problem.score(allocation)
                if value < best_score:
                    best, best_score = allocation, value
                if table is not None:
                    key = frozenset(order)
                    if key not in table or value < table[key][0]:
                        table[key] = value, allocation
            if len(order) == problem.model.num_layers:
                continue
            for i, gpu in enumerate(ids):
                if mask & (1 << i):
                    continue
                edge = problem.links.get((ids[last], gpu))
                if edge is None:
                    continue
                state = mask | (1 << i), i
                value = max(network, edge)
                previous = following.get(state)
                if previous is None or value < previous[0]:
                    following[state] = value, (*order, gpu)
        frontier = following
        if not frontier:
            break
    return Search(best, inspected, "complete" if best else "infeasible", perf_counter() - start)


def dp_lookup(problem: PlacementProblem, table: dict) -> Search:
    """Best recorded placement whose GPUs are all still available.

    Scores depend only on the GPUs in a placement, so entries recorded on the
    full pool stay valid. The answer equals rerunning a completed DP on the
    remaining GPUs.
    """
    start = perf_counter()
    available = set(problem.ids)
    best = min(((value, allocation) for gpus, (value, allocation) in table.items()
                if gpus <= available), key=lambda entry: entry[0], default=None)
    allocation = best[1] if best else None
    return Search(allocation, len(table), "complete" if allocation else "infeasible",
                  perf_counter() - start)


def heuristic(problem: PlacementProblem, *, budget: int = 768, physical: bool = False,
              warm_start: tuple[str, ...] | None = None) -> Search:
    """Bounded beam across stage counts followed by existing order neighbors.

    With ``warm_start``, skip the beam and seed the neighbor search with that
    order restricted to available GPUs, plus each unused GPU inserted at each
    position.
    """
    if budget < 1:
        raise ValueError("Budget must be positive")
    start = perf_counter()
    ids = problem.ids
    if sum(problem.capacities.values()) < problem.model.num_layers:
        return Search(None, 0, "infeasible", perf_counter() - start)
    # Start several pipelines, then grow using cheap boundary/compute ranks.
    ranked = sorted(ids, key=lambda g: (problem.compute[g], -problem.capacities[g], g))
    beam = [(g,) for g in ranked[:8]]
    best = None
    best_key = (float("inf"), float("inf"))
    inspected = 0
    seen = set()

    def assess(order):
        nonlocal best, best_key, inspected
        seen.add(order)
        inspected += 1
        candidate = problem.balanced(order)
        if candidate is None:
            return (1, -sum(problem.capacities[g] for g in order))
        value = problem.score(candidate, physical=physical)
        # Break plateaus by total service then continue exploring longer paths.
        key = (value, sum(problem.compute[g] * n for g, n in zip(order, candidate.layer_counts))
               + sum(problem.links[p] for p in zip(order, order[1:])))
        if key < best_key:
            best, best_key = candidate, key
        return (0, *key)

    if warm_start is not None:
        kept = tuple(g for g in warm_start if g in ids)
        unused = [g for g in ranked if g not in kept]
        seeds = [kept] if kept else []
        seeds += [(*kept[:i], g, *kept[i:]) for i in range(len(kept) + 1) for g in unused]
        for order in seeds:
            if inspected == budget:
                break
            if order not in seen:
                assess(order)
    else:
        for _ in range(min(len(ids), problem.model.num_layers)):
            candidates = sorted((assess(order), order) for order in islice(beam, budget - inspected))
            if not candidates or inspected == budget:
                break
            beam = []
            for _, order in candidates[:4]:
                unused = sorted((g for g in ranked if g not in order and (order[-1], g) in problem.links),
                                key=lambda g: (max(problem.links[order[-1], g], problem.compute[g]),
                                               -problem.capacities[g], g))
                beam.extend((*order, g) for g in unused[:8])
            # Leave some budget for insertion, removal, replacement, and order changes.
            if inspected >= budget // 2 and best is not None:
                break
    while best is not None and inspected < budget:
        previous = best
        for order in _neighbor_orders(best.gpu_ids, ids):
            if order not in seen and len(order) <= problem.model.num_layers:
                assess(order)
                if inspected == budget:
                    break
        if previous == best:
            break
    status = "budget" if inspected == budget else ("complete" if best else "no_feasible_seed")
    return Search(best, inspected, status, perf_counter() - start)


def baseline(problem: PlacementProblem, strategy: str, *, seed: int = 0) -> Search:
    start = perf_counter()
    ids = problem.ids
    best = None
    inspected = 0
    best_key = (float("inf"),)
    if strategy == "compute":
        ranked = sorted(ids, key=lambda g: (problem.compute[g], g))
        orders = [tuple(ranked[:i]) for i in range(1, min(len(ids), problem.model.num_layers) + 1)]
    elif strategy == "network":
        # Greedy locality paths from every start, with no compute-dependent ranking.
        orders = []
        for first in ids:
            order = (first,)
            while len(order) < min(len(ids), problem.model.num_layers) and sum(
                problem.capacities[g] for g in order
            ) < problem.model.num_layers:
                following = [g for g in ids if g not in order and (order[-1], g) in problem.links]
                if not following:
                    break
                nxt = min(following, key=lambda g: (problem.links[order[-1], g], g))
                order += (nxt,)
            orders.append(order)
    elif strategy == "random":
        rng = np.random.default_rng(seed)
        orders = []
        for _ in range(32):
            if not ids:
                break
            shuffled = tuple(str(g) for g in rng.permutation(ids))
            size = int(rng.integers(1, min(len(ids), problem.model.num_layers) + 1))
            orders.append(shuffled[:size])
            if sum(problem.capacities[g] for g in shuffled[:size]) < problem.model.num_layers:
                orders.append(shuffled[:problem.model.num_layers])
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    for order in orders:
        if not order:
            continue
        inspected += 1
        alloc = problem.balanced(order, even=strategy in {"network", "random"})
        if alloc is None:
            continue
        if strategy == "compute":
            key = (max(problem.compute[g] * n for g, n in zip(order, alloc.layer_counts)),)
        elif strategy == "network":
            demands = [problem.links[p] for p in zip(order, order[1:])]
            key = (max(demands, default=0), sum(demands), order)
        else:
            key = (0,)
        if key < best_key:
            best, best_key = alloc, key
        if strategy == "random":
            break
    return Search(best, inspected, "complete" if best else "infeasible", perf_counter() - start)


def exhaustive_physical(problem: PlacementProblem) -> Search:
    """Enumerate small ordered subsets with their optimal layer split.

    Network demand is independent of layer counts, so balancing each order
    minimizes its score over all feasible positive integer layer assignments.
    """
    if len(problem.ids) > 8:
        raise ValueError("Exhaustive search is restricted to at most eight GPUs")
    start = perf_counter()
    best = None
    best_score = float("inf")
    inspected = 0
    for size in range(1, min(len(problem.ids), problem.model.num_layers) + 1):
        for order in permutations(problem.ids, size):
            inspected += 1
            allocation = problem.balanced(order)
            if allocation is not None:
                value = problem.score(allocation, physical=True)
                if value < best_score:
                    best, best_score = allocation, value
    return Search(best, inspected, "complete" if best else "infeasible", perf_counter() - start)
