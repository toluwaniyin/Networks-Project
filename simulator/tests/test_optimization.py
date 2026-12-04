from dataclasses import replace

import pytest

from simulator.config import Allocation, GPU, ModelConfig, NetworkLink, Topology, Workload
from simulator.optimization.baselines import (
    all_gpus_baseline,
    compute_only_baseline,
    network_only_baseline,
    replicas_baseline,
)
from simulator.optimization.exhaustive import exhaustive_search
from simulator.profiles import ComputeProfile, ProfilePoint


def gpu(gpu_id, seconds, memory=1000):
    profile = ComputeProfile("Synthetic", (ProfilePoint(1, 1, 1, seconds),))
    return GPU(gpu_id, "synthetic", memory, profile, profile)


@pytest.fixture
def scenario():
    model = ModelConfig(2, 20, 1, 1, 1, 1, 1, 1, 1)
    workload = Workload(1, 1, 1, 2, 2)
    topology = Topology((gpu("b", 1), gpu("a", 1)), (NetworkLink("a", "b", 80, 0.5),))
    return topology, model, workload


def test_exhaustive_reports_throughput_and_latency_winners_separately(scenario):
    result = exhaustive_search(*scenario)
    assert result.completed
    assert (result.candidates_checked, result.feasible_evaluated) == (4, 3)
    assert result.best_throughput.allocation == Allocation(("a", "b"), (1, 1))
    assert result.best_throughput.makespan_seconds == pytest.approx(3.6)
    assert result.minimum_latency.allocation == Allocation(("a",), (2,))
    assert result.minimum_latency.mean_request_latency_seconds == 3


def test_budget_counts_infeasible_candidates_and_exact_boundary(scenario):
    partial = exhaustive_search(*scenario, search_budget=3)
    assert not partial.completed
    assert partial.candidates_checked == partial.feasible_evaluated == 3
    exact = exhaustive_search(*scenario, search_budget=4)
    assert exact.completed and exact.candidates_checked == 4 and exact.feasible_evaluated == 3
    empty = exhaustive_search(*scenario, search_budget=0)
    assert not empty.completed and empty.best_throughput is None
    with pytest.raises(ValueError, match="Search budget"):
        exhaustive_search(*scenario, search_budget=-1)


def test_optional_gpu_does_not_reduce_exact_optimum(scenario):
    topology, model, workload = scenario
    single = Topology((topology.gpu("a"),), ())
    narrower = exhaustive_search(single, model, workload)
    wider = exhaustive_search(topology, model, workload)
    assert wider.best_throughput.output_tokens_per_second >= (
        narrower.best_throughput.output_tokens_per_second
    )


def test_required_gpu_search_partitions_the_unrestricted_search_space(scenario):
    topology, model, workload = scenario
    optional = "b"
    # Slow the optional GPU and the link so its required placement loses.
    topology = Topology((topology.gpu("a"), gpu(optional, 4)), (
        NetworkLink("a", optional, 80, 10),
    ))
    required = exhaustive_search(topology, model, workload, required_gpu_ids=(optional,))
    excluded = exhaustive_search(Topology((topology.gpu("a"),), ()), model, workload)
    unrestricted = exhaustive_search(topology, model, workload)

    assert required.completed and excluded.completed and unrestricted.completed
    assert required.candidates_checked + excluded.candidates_checked == unrestricted.candidates_checked
    assert optional in required.best_throughput.allocation.gpu_ids
    assert required.best_throughput.output_tokens_per_second < excluded.best_throughput.output_tokens_per_second
    assert unrestricted.best_throughput == excluded.best_throughput
    with pytest.raises(ValueError, match="Required GPUs"):
        exhaustive_search(topology, model, workload, required_gpu_ids=("absent",))


def test_all_gpus_finds_directed_order_and_respects_memory(scenario):
    _, model, workload = scenario
    model = replace(model, num_layers=4, total_parameters=40)
    topology = Topology((gpu("a", 1, memory=18), gpu("b", 1)), (NetworkLink("b", "a", 80, 0),))
    result = all_gpus_baseline(topology, model, workload)
    assert result.allocation == Allocation(("b", "a"), (3, 1))
    assert all_gpus_baseline(replace(topology, links=()), model, workload) is None


def test_compute_only_uses_weighted_layers_and_ignores_link_cost(scenario):
    _, model, workload = scenario
    model = replace(model, num_layers=4)
    topology = Topology((gpu("a", 1), gpu("b", 2)), (NetworkLink("a", "b", 8, 100),))
    result = compute_only_baseline(topology, model, workload)
    cheap = replace(topology, links=(NetworkLink("a", "b", 800, 0),))
    assert result.allocation == Allocation(("a", "b"), (3, 1))
    assert compute_only_baseline(cheap, model, workload).allocation == result.allocation
    assert result.makespan_seconds > 100


def test_network_only_prefers_lower_transfer_cost_without_compute_score(scenario):
    _, model, workload = scenario
    topology = Topology((gpu("a", 1), gpu("b", 100), gpu("c", 200)), (
        NetworkLink("a", "b", 80, 2),
        NetworkLink("b", "c", 80, 0),
    ))
    assert network_only_baseline(topology, model, workload).allocation == Allocation(
        ("b", "c"), (1, 1)
    )


def test_replicas_serve_independent_requests_and_prefer_fast_idle_gpu(scenario):
    _, model, workload = scenario
    topology = Topology((gpu("a", 2), gpu("b", 1)), ())
    result = replicas_baseline(topology, model, replace(workload, total_requests=3))
    assert result.allocation == ("a", "b")
    assert result.makespan_seconds == 4
    assert result.mean_request_latency_seconds == pytest.approx(10 / 3)
    assert result.output_tokens_per_second == pytest.approx(3 / 4)
    assert result.gpu_utilization == {"a": 1, "b": 1}
    assert result.link_utilization == {}
    limited = replicas_baseline(topology, model, replace(workload, concurrent_microbatches=1))
    assert limited.gpu_utilization == {"a": 0, "b": 1}


def test_replicas_use_one_batch_memory_and_report_infeasibility(scenario):
    _, model, workload = scenario
    topology = Topology((gpu("a", 1, memory=28), gpu("b", 1, memory=27)), ())
    assert replicas_baseline(topology, model, workload).allocation == ("a",)
    topology = Topology((topology.gpu("b"),), ())
    assert replicas_baseline(topology, model, workload) is None
    assert exhaustive_search(topology, model, workload).best_throughput is None
