from dataclasses import replace

import pytest

from simulator.config import Allocation, GPU, ModelConfig, NetworkLink, Topology
from simulator.costs import (
    gpu_memory_bytes, kv_cache_bytes, validate_allocation, weight_bytes,
)
from simulator.profiles import ComputeProfile, ProfilePoint


@pytest.fixture
def scenario():
    prefill = ComputeProfile("Synthetic", (
        ProfilePoint(1, 10, 4, 0.04),
        ProfilePoint(1, 20, 4, 0.08),
        ProfilePoint(3, 10, 4, 0.12),
        ProfilePoint(3, 20, 4, 0.24),
    ))
    decode = ComputeProfile("Synthetic", (ProfilePoint(2, 12, 4, 0.004),))
    a = GPU("a", "synthetic-a", 3232, prefill, decode, 128)
    b = replace(a, id="b")
    topology = Topology((a, b), (NetworkLink("a", "b", 8_000_000, 0.002),))
    model = ModelConfig(4, 1000, 16, 4, 2, 4, 2, 2, 2)
    return topology, model, (3, 12)


def test_kv_and_weight_sizes(scenario):
    _, model, _ = scenario
    assert kv_cache_bytes(model, 3, 12, 2) == 2304
    assert weight_bytes(model, 2) == 1000
    assert weight_bytes(replace(model, total_parameters=1001, bytes_per_weight=0.5), 1) == 126


def test_memory_boundary(scenario):
    topology, model, memory = scenario
    allocation = Allocation(("a", "b"), (2, 2))
    gpu = topology.gpu("a")
    assert gpu_memory_bytes(gpu, model, memory, 2) == 3432
    exact = replace(gpu, memory_capacity_bytes=3432)
    validate_allocation(allocation, replace(topology, gpus=(exact, replace(exact, id="b"))),
                        model, memory)
    short = replace(exact, memory_capacity_bytes=3431)
    with pytest.raises(ValueError, match="needs 3432 bytes"):
        validate_allocation(allocation, replace(topology, gpus=(short, replace(exact, id="b"))),
                            model, memory)


def test_pipeline_connectivity_and_single_gpu(scenario):
    topology, model, memory = scenario
    topology = replace(topology, gpus=tuple(
        replace(gpu, memory_capacity_bytes=7000) for gpu in topology.gpus
    ))
    validate_allocation(Allocation(("a",), (4,)), topology, model, memory)
    validate_allocation(Allocation(("a", "b"), (1, 3)), topology, model, memory)
    with pytest.raises(ValueError, match="Missing directed link"):
        validate_allocation(Allocation(("b", "a"), (3, 1)), topology, model, memory)
    with pytest.raises(ValueError, match="Unknown GPU"):
        validate_allocation(Allocation(("c",), (4,)), topology, model, memory)
    with pytest.raises(ValueError, match="sum"):
        validate_allocation(Allocation(("a", "b"), (1, 2)), topology, model, memory)


@pytest.mark.parametrize("ids, counts", [
    ((), ()), (("a", "b"), (4,)), (("a", "a"), (2, 2)),
    (("a", "b"), (0, 4)), (("a",), (4.0,)),
])
def test_invalid_partitions(ids, counts):
    with pytest.raises(ValueError):
        Allocation(ids, counts)


def test_compute_interpolation_and_extrapolation(scenario):
    topology, _, _ = scenario
    gpu = topology.gpu("a")
    interpolated = gpu.prefill_profile.estimate(2, 15, 2)
    assert interpolated.seconds == pytest.approx(0.06)
    assert not interpolated.extrapolated
    extrapolated = gpu.prefill_profile.estimate(2, 25, 2)
    assert extrapolated.seconds == pytest.approx(0.10)
    assert extrapolated.extrapolated
    assert gpu.decode_profile.estimate(2, 12, 2).seconds == pytest.approx(0.002)
    assert gpu.decode_profile.estimate(1, 12, 2).extrapolated


def test_profile_requires_complete_grid(scenario):
    topology, _, _ = scenario
    profile = topology.gpu("a").prefill_profile
    with pytest.raises(ValueError, match="complete grid"):
        replace(profile, points=profile.points[:-1])


@pytest.mark.parametrize("bandwidth, latency", [(0, 0), (float("inf"), 0), (1, -1)])
def test_invalid_network_link(bandwidth, latency):
    with pytest.raises(ValueError):
        NetworkLink("a", "b", bandwidth, latency)
