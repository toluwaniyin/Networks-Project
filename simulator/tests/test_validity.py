"""Focused batching, calibrated timing, and directed contention checks."""
import pytest

from simulator.allocator import PlacementProblem, exhaustive_physical, heuristic
from simulator.calibration.vidur_profiles import validation_points, vidur_profiles
from simulator.config import Allocation, GPU, ModelConfig
from simulator.profiles import ComputeProfile, ProfilePoint
from simulator.simulator import simulate_stream
from simulator.topology import clos
from simulator.workloads import Request

MODEL = ModelConfig(4, 400, 64, 4, 2, 16, 2, 2, 2)
FIXED = ComputeProfile("fixed time", (ProfilePoint(1, 1, 1, .01),))


def test_packed_prefill_decode_shrink_and_partial_arrival():
    context = ComputeProfile("decode context", tuple(
        ProfilePoint(batch, length, 1, batch * length / 1000)
        for batch in (1, 2) for length in (2, 10)
    ))
    gpus = tuple(GPU(f"g{i}", "test", 10**6, FIXED, context) for i in range(2))
    topology = clos(gpus, racks=1, access_bps=1024, access_latency=0)
    allocation = Allocation(("g0", "g1"), (2, 2))
    requests = (Request(0, 0, 2, 1), Request(1, 0, 4, 3), Request(2, 20, 2, 1))
    run = simulate_stream(allocation, topology, MODEL, requests, 2, batch_size=2)
    assert run.admission == {0: 0, 1: 0, 2: 20}
    # Six packed prompt tokens, followed by one token on each decode pass.
    assert run.first_token == pytest.approx({0: 6.04, 1: 6.04, 2: 22.04})
    assert run.completion[1] == pytest.approx(6.04 + 2 + 4 * (.005 + .006))
    edge = ("g0", "tor:0")
    assert run.metrics.link_utilization[edge] * run.metrics.makespan_seconds == pytest.approx(10)


def test_physical_demand_aggregates_by_direction_at_path_rate():
    gpus = tuple(GPU(f"g{i}", "test", 10**6, FIXED, FIXED) for i in range(10))
    topology = clos(gpus, racks=2, available=frozenset(("g0", "g1", "g8", "g9")),
                    uplink_bps=8192, access_latency=0, uplink_latency=0)
    problem = PlacementProblem(topology, MODEL, [(8, 1)], 1)
    alternating = Allocation(("g0", "g8", "g1", "g9"), (1, 1, 1, 1))
    assert problem.score(alternating) == pytest.approx(1)
    assert problem.score(alternating, physical=True) == pytest.approx(2)
    run = simulate_stream(alternating, topology, MODEL, (Request(0, 0, 8, 1),))
    busy = {edge: fraction * run.metrics.makespan_seconds
            for edge, fraction in run.metrics.link_utilization.items()}
    assert busy["g0", "tor:0"] == pytest.approx(1)
    assert busy["tor:0", "spine:1"] == pytest.approx(2)
    assert busy["spine:1", "tor:0"] == pytest.approx(1)
    optimum = exhaustive_physical(problem)
    found = heuristic(problem, physical=True)
    assert problem.score(found.allocation, physical=True) == pytest.approx(
        problem.score(optimum.allocation, physical=True)
    )


def test_vidur_context_dependency_and_validation_domain():
    _, decode = vidur_profiles("A100")
    assert decode.estimate(4, 4001, 1).seconds > decode.estimate(4, 33, 1).seconds
    prefill, _ = vidur_profiles("H100")
    assert prefill.estimate(8, 2048, 1).extrapolated
    assert prefill.estimate(1, 10, 1).extrapolated
    assert not prefill.estimate(1, 1024, 1).extrapolated
    assert all(not row["extrapolated"] for row in validation_points())


def test_allocator_batch_service_matches_a_single_saturated_group():
    gpus = tuple(GPU(f"g{i}", "test", 10**6, FIXED, FIXED) for i in range(2))
    topology = clos(gpus, racks=1, access_bps=1024, access_latency=.5)
    pairs = [(2, 1), (4, 3)]
    problem = PlacementProblem(topology, MODEL, pairs, 2, batch_size=2)
    allocation = Allocation(("g0", "g1"), (2, 2))
    requests = tuple(Request(i, 0, *lengths) for i, lengths in enumerate(pairs))
    run = simulate_stream(allocation, topology, MODEL, requests, 2, batch_size=2)
    seconds = run.metrics.makespan_seconds
    assert problem.compute["g0"] * 2 == pytest.approx(run.metrics.gpu_utilization["g0"] * seconds / 2)
    assert problem.serialization["g0", "g1"] == pytest.approx(4)
    assert problem.links["g0", "g1"] == pytest.approx(5.5)


def test_batched_memory_is_reserved_for_all_active_sequences():
    gpu = GPU("g0", "test", 10_000, FIXED, FIXED)
    topology = clos((gpu,), racks=1)
    placement = Allocation(("g0",), (4,))
    requests = (Request(0, 0, 8, 1), Request(1, 0, 8, 1))
    simulate_stream(placement, topology, MODEL, requests, 1)
    with pytest.raises(ValueError, match="needs .* bytes"):
        simulate_stream(placement, topology, MODEL, requests, 4, batch_size=4)
