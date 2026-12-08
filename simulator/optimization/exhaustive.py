"""Exact placement search for small GPU pools and model depths."""

from dataclasses import dataclass
from itertools import combinations, permutations
from time import perf_counter

from ..config import Allocation, ModelConfig, Topology, Workload
from ..costs import validate_allocation
from ..pipeline import PipelineResult, simulate_pipeline


@dataclass(frozen=True)
class ExhaustiveResult:
    best_throughput: PipelineResult | None
    minimum_latency: PipelineResult | None
    candidates_checked: int
    feasible_evaluated: int
    completed: bool
    runtime_seconds: float


def exhaustive_search(
    topology: Topology,
    model: ModelConfig,
    workload: Workload,
    *,
    search_budget: int | None = None,
    required_gpu_ids: tuple[str, ...] = (),
) -> ExhaustiveResult:
    """Enumerate ordered subsets and positive layer partitions.

    An optional constraint restricts the search to placements containing all
    required GPU IDs. The budget counts all candidates in that search space,
    including infeasible ones.
    Minimum latency means mean request latency. Ties favor the other metric,
    then enumeration order. A truncated search reports best-so-far results.
    """
    if search_budget is not None and (type(search_budget) is not int or search_budget < 0):
        raise ValueError("Search budget must be a nonnegative integer or None")
    started = perf_counter()
    ids = sorted(gpu.id for gpu in topology.gpus if topology.is_available(gpu.id))
    required = set(required_gpu_ids)
    if not required.issubset(ids):
        raise ValueError("Required GPUs must exist in the topology")
    best = fastest = None
    checked = feasible = 0
    optional = [gpu for gpu in ids if gpu not in required]

    for size in range(max(1, len(required)), min(len(ids), model.num_layers) + 1):
        subsets = (sorted((*required, *extra)) for extra in combinations(optional, size - len(required)))
        orders = (order for subset in subsets for order in permutations(subset)) if required else permutations(ids, size)
        for order in orders:
            for cuts in combinations(range(1, model.num_layers), size - 1):
                if checked == search_budget:
                    return ExhaustiveResult(best, fastest, checked, feasible, False,
                                            perf_counter() - started)
                checked += 1
                boundaries = (0, *cuts, model.num_layers)
                layers = tuple(end - start for start, end in zip(boundaries, boundaries[1:]))
                candidate = Allocation(order, layers)
                try:
                    validate_allocation(candidate, topology, model, workload)
                except ValueError:
                    continue
                result = simulate_pipeline(candidate, topology, model, workload)
                feasible += 1
                result_key = (-result.output_tokens_per_second, result.mean_request_latency_seconds)
                if best is None or result_key < (
                    -best.output_tokens_per_second, best.mean_request_latency_seconds
                ):
                    best = result
                if fastest is None or result_key[::-1] < (
                    fastest.mean_request_latency_seconds, -fastest.output_tokens_per_second
                ):
                    fastest = result

    return ExhaustiveResult(best, fastest, checked, feasible, True, perf_counter() - started)
