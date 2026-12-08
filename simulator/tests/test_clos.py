"""Physical routing, streaming, surrogate optimality and control-plane tests."""

from dataclasses import replace
from itertools import combinations, permutations

import numpy as np
import pytest

from simulator.config import Allocation, GPU, ModelConfig, Workload
from simulator.allocator import PlacementProblem, dynamic_program
from simulator.pipeline import simulate_pipeline
from simulator.profiles import ComputeProfile, ProfilePoint
from simulator.simulator import SwitchPlan, simulate_stream, switching_savings
from simulator.topology import clos
from simulator.workloads import Request, sample_requests

PROFILE = ComputeProfile("test", (ProfilePoint(1, 1, 1, .01),))
MODEL = ModelConfig(4, 400, 64, 4, 2, 16, 2, 2, 2)


def fabric(**kwargs):
    gpus = tuple(GPU(f"g{i}", "test", 10_000, PROFILE, PROFILE) for i in range(24))
    return clos(gpus, **kwargs)


def test_poisson_reproducibility_and_independence():
    a = sample_requests([(10, 3), (80, 7)], 10_000, seed=64, arrival_rate=4)
    b = sample_requests([(10, 3), (80, 7)], 10_000, seed=64, arrival_rate=4)
    c = sample_requests([(10, 3), (80, 7)], 10_000, seed=64)
    assert a == b
    assert [(r.prompt, r.output) for r in a] == [(r.prompt, r.output) for r in c]
    assert np.mean(np.diff([0, *(r.arrival for r in a)])) == pytest.approx(.25, rel=.03)
    assert all(r.arrival == 0 for r in c)


def test_routing_and_residual_bandwidth():
    tor_link = ("tor:0", "spine:1")
    t = fabric(access_bps=200, uplink_bps=100, access_latency=.001, uplink_latency=.002,
               background=.25, overrides={tor_link: .9}, available=frozenset({"g0", "g1", "g8"}))
    assert t.physical_paths["g0", "g1"] == (("g0", "tor:0"), ("tor:0", "g1"))
    assert t.physical_paths["g0", "g8"] == (
        ("g0", "tor:0"), tor_link, ("spine:1", "tor:1"), ("tor:1", "g8")
    )
    assert t.link("g0", "g1").bandwidth_bits_per_second == 150
    assert t.link("g0", "g8").bandwidth_bits_per_second == pytest.approx(10)
    assert t.link("g0", "g8").latency_seconds == pytest.approx(.006)
    assert t.physical_links["g9", "tor:1"].residual == 150
    assert not t.is_available("g9")


def test_physical_link_contention():
    t = fabric(access_bps=20_000, uplink_bps=10_000, access_latency=0, uplink_latency=0)
    allocation = Allocation(("g0", "g8", "g1", "g9"), (1, 1, 1, 1))
    requests = tuple(Request(i, 0, 1, 1) for i in range(8))
    # g0->g8 and g1->g9 each serialize 1024 bits per request on the same
    # directed uplink. A synthetic isolated resource removes just that conflict.
    shared = ("tor:0", "spine:1")
    edge = ("g1", "g9")
    paths = dict(t.physical_paths)
    isolated_edge = ("tor:0:isolated", "spine:1")
    paths[edge] = tuple(isolated_edge if p == shared else p for p in paths[edge])
    # The complementary downlink is also shared by these two boundaries.
    down = ("spine:1", "tor:1")
    paths[edge] = tuple(("spine:1", "tor:1:isolated") if p == down else p for p in paths[edge])
    isolated = replace(t, physical_paths=paths)
    contended = simulate_stream(allocation, t, MODEL, requests)
    separate = simulate_stream(allocation, isolated, MODEL, requests)
    duration = contended.metrics.makespan_seconds
    assert contended.metrics.link_utilization[shared] * duration == pytest.approx(16 * 1024 / 10_000)
    assert duration > separate.metrics.makespan_seconds
    legacy = simulate_pipeline(allocation, t, MODEL, Workload(1, 1, 1, len(requests), len(requests)))
    assert legacy.makespan_seconds == pytest.approx(duration)
    assert legacy.link_utilization[shared] == pytest.approx(contended.metrics.link_utilization[shared])


def test_arrival_admission_memory_and_autoregression():
    t = fabric(available=frozenset({"g0"}))
    allocation = Allocation(("g0",), (4,))
    requests = (Request(7, .25, 1, 3), Request(9, .26, 2, 2))
    run = simulate_stream(allocation, t, MODEL, requests, 1)
    assert run.admission == {7: .25, 9: pytest.approx(.37)}
    assert run.first_token == {7: pytest.approx(.29), 9: pytest.approx(.41)}
    assert run.completion == {7: pytest.approx(.37), 9: pytest.approx(.45)}
    with pytest.raises(ValueError, match="unavailable"):
        simulate_stream(Allocation(("g1",), (4,)), t, MODEL, requests, 1)
    with pytest.raises(ValueError, match="needs"):
        simulate_stream(allocation, t, MODEL, (*requests, Request(8, 1, 100, 1)), 1)


def test_dp_matches_surrogate_enumeration():
    p = PlacementProblem(fabric(available=frozenset({"g0", "g8", "g16"}),
                                background=.9), MODEL, [(3, 2), (10, 4)], 1)
    enumerated = []
    for k in range(1, len(p.ids) + 1):
        for order in permutations(p.ids, k):
            for cuts in combinations(range(1, MODEL.num_layers), k - 1):
                bounds = (0, *cuts, MODEL.num_layers)
                layers = tuple(y - x for x, y in zip(bounds, bounds[1:]))
                if all(n <= p.capacities[g] for n, g in zip(layers, order, strict=True)):
                    enumerated.append(p.score(Allocation(order, layers)))
    result = dynamic_program(p)
    assert result.status == "complete"
    assert p.score(result.allocation) == pytest.approx(min(enumerated))
    assert dynamic_program(p, timeout=0).status == "timeout"


def test_control_plane_decisions_and_drain():
    t = fabric(available=frozenset({"g0", "g1"}))
    initial = Allocation(("g0",), (4,))
    candidate = Allocation(("g1",), (4,))
    requests = tuple(Request(i, i * .005, 1, 3) for i in range(6))
    assert switching_savings(100, 10, 20, 4) == pytest.approx(1)
    plan = SwitchPlan(.08, candidate, 10, 20, 3, .13)
    run = simulate_stream(initial, t, MODEL, requests, 1, deploy_at=.05, switch=plan, timeline=True)
    assert run.decision == "switched"
    assert run.drained_at == pytest.approx(.17)
    assert run.switch_at == pytest.approx(.30)
    assert run.admission[1] == pytest.approx(.30)
    assert run.completion[5] == pytest.approx(.90)
    assert run.completion.keys() == run.admission.keys() == {r.id for r in requests}
    assert sum(run.output_by_second.values()) == 18
    assert run.metrics.makespan_seconds == pytest.approx(.90)
    for changed, status in (
        (replace(plan, cost=10), "not_worthwhile"),
        (replace(plan, ready_at=10), "dp_after_completion"),
        (replace(plan, allocation=initial), "same_allocation"),
        (replace(plan, candidate_rate=9), "no_improvement"),
        (replace(plan, available=lambda time: frozenset({"g0", "g1"} if time < .1 else {"g0"})),
         "unavailable"),
    ):
        result = simulate_stream(initial, t, MODEL, requests, 1, deploy_at=.05, switch=changed)
        assert result.decision == status
        assert len(result.completion) == len(requests)
