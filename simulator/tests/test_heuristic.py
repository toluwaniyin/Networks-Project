from dataclasses import replace
from random import Random

import pytest

from simulator.config import Allocation, GPU, ModelConfig, NetworkLink, Topology, Workload
from simulator.optimization.exhaustive import exhaustive_search
from simulator.optimization.heuristic import optimality_gap_percent, topology_aware_search
from simulator.profiles import ComputeProfile, ProfilePoint


def make_gpu(gpu_id, seconds, memory=1000):
    profile = ComputeProfile("Synthetic", (ProfilePoint(1, 2, 1, seconds),))
    return GPU(gpu_id, "synthetic", memory, profile, profile)


def test_heuristic_adds_gpu_and_uses_faster_direction():
    topology = Topology((make_gpu("a", 1), make_gpu("b", 1)), (
        NetworkLink("a", "b", 80, 0),
        NetworkLink("b", "a", 80, 20),
    ))
    model = ModelConfig(2, 20, 1, 1, 1, 1, 1, 1, 1)
    workload = Workload(2, 1, 1, 2, 3)
    result = topology_aware_search(topology, model, workload)
    assert [step.allocation for step in result.history] == [
        Allocation(("a",), (2,)),
        Allocation(("a", "b"), (1, 1)),
    ]
    # The third batch is admitted at 2.2 and takes another 2.2 seconds.
    assert result.best.makespan_seconds == pytest.approx(4.4)
    assert result.history[-1].optimistic_tokens_per_second == pytest.approx(1)
    assert result.history[0].output_tokens_per_second < result.history[1].output_tokens_per_second
    assert optimality_gap_percent(result, exhaustive_search(topology, model, workload)) == 0


def test_multi_gpu_seed_when_no_single_gpu_has_enough_memory():
    gpus = (make_gpu("a", 1, 16), make_gpu("b", 1, 16), make_gpu("c", 1, 16))
    links = (NetworkLink("c", "a", 80, 0), NetworkLink("a", "b", 80, 0))
    topology = Topology(gpus, links)
    model = ModelConfig(3, 30, 1, 1, 1, 1, 1, 1, 1)
    workload = Workload(2, 1, 1, 1, 1)
    result = topology_aware_search(topology, model, workload)

    assert result.history[0].allocation == Allocation(("c", "a", "b"), (1, 1, 1))
    assert result.best.makespan_seconds == pytest.approx(3.4)
    disconnected = topology_aware_search(replace(topology, links=links[:1]), model, workload)
    assert disconnected.stop_reason == "no_seed_found"
    assert disconnected.best is None
    assert disconnected.simulations == 0


def test_simulation_budget_and_truncated_gap():
    topology = Topology((make_gpu("a", 2), make_gpu("b", 1)), ())
    model = ModelConfig(2, 20, 1, 1, 1, 1, 1, 1, 1)
    workload = Workload(2, 1, 1, 1, 1)
    heuristic = topology_aware_search(topology, model, workload, search_budget=1)

    assert heuristic.best.allocation == Allocation(("b",), (2,))
    assert heuristic.stop_reason == "budget" and heuristic.simulations == 1
    assert optimality_gap_percent(
        heuristic, exhaustive_search(topology, model, workload, search_budget=1)
    ) is None
    with pytest.raises(ValueError, match="shortlist_size"):
        topology_aware_search(topology, model, workload, shortlist_size=0)


@pytest.mark.parametrize("seed", [4, 19, 1729])
def test_heuristic_stays_within_exact_optimum_on_small_heterogeneous_cases(seed):
    rng = Random(seed)
    ids = ("a", "b", "c")
    gpus = tuple(make_gpu(gpu_id, rng.uniform(0.4, 2.0)) for gpu_id in ids)
    links = tuple(
        NetworkLink(source, target, rng.uniform(10, 80), rng.uniform(0, 1))
        for source in ids for target in ids if source != target
    )
    topology = Topology(gpus, links)
    model = ModelConfig(4, 40, 1, 1, 1, 1, 1, 1, 1)
    workload = Workload(2, 3, 2, 2, 5, seed)
    heuristic = topology_aware_search(topology, model, workload, search_budget=20)
    exact = exhaustive_search(topology, model, workload)
    assert exact.completed
    assert heuristic.simulations <= 20
    assert heuristic.best.output_tokens_per_second <= exact.best_throughput.output_tokens_per_second
    assert 0 <= optimality_gap_percent(heuristic, exact) < 100
    for step in heuristic.history:
        assert step.output_tokens_per_second <= step.optimistic_tokens_per_second + 1e-12
