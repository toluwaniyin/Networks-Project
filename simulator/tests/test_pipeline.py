from dataclasses import replace

import pytest

from simulator.config import Allocation, GPU, ModelConfig, NetworkLink, Topology, Workload
from simulator.pipeline import simulate_pipeline
from simulator.profiles import ComputeProfile, ProfilePoint


@pytest.fixture
def scenario():
    gpu_a = GPU(
        "a", "synthetic-a", 10_000,
        ComputeProfile("Synthetic", (ProfilePoint(1, 2, 1, 2), ProfilePoint(2, 2, 1, 4))),
        ComputeProfile("Synthetic", (ProfilePoint(1, 3, 1, 4), ProfilePoint(1, 4, 1, 6))),
    )
    gpu_b = GPU(
        "b", "synthetic-b", 10_000,
        ComputeProfile("Synthetic", (ProfilePoint(1, 2, 1, 3),)),
        ComputeProfile("Synthetic", (ProfilePoint(1, 3, 1, 5), ProfilePoint(1, 4, 1, 7))),
    )
    topology = Topology((gpu_a, gpu_b), (NetworkLink("a", "b", 16, 0),))
    model = ModelConfig(2, 100, 1, 1, 1, 1, 2, 1, 2)
    return topology, model, Allocation(("a", "b"), (1, 1))


def test_single_gpu(scenario):
    topology, model, _ = scenario
    allocation = Allocation(("a",), (2,))
    result = simulate_pipeline(allocation, topology, model, Workload(2, 2, 1, 1, 1))

    assert result.allocation == allocation
    assert result.makespan_seconds == 12  # Four seconds of prefill and eight of decode.
    assert result.mean_time_to_first_token_seconds == 4
    assert result.mean_time_per_output_token_seconds == 8
    assert result.gpu_utilization == {"a": 1}
    assert result.link_utilization == {}
    assert result.communication_bottleneck is None


def test_single_request_matches_sum_of_costs(scenario):
    topology, model, allocation = scenario
    result = simulate_pipeline(allocation, topology, model, Workload(2, 3, 1, 1, 1))

    assert result.makespan_seconds == 6 + 9.5 + 13.5
    assert result.mean_time_to_first_token_seconds == 6
    assert result.mean_time_per_output_token_seconds == 11.5
    assert result.mean_request_latency_seconds == result.p95_request_latency_seconds == 29
    assert result.output_tokens_per_second == pytest.approx(3 / 29)
    assert result.requests_per_second == pytest.approx(1 / 29)
    assert result.link_utilization == {("a", "b"): pytest.approx(2 / 29)}


def test_microbatches_overlap_and_share_gpu_fifo(scenario):
    topology, model, allocation = scenario
    result = simulate_pipeline(allocation, topology, model, Workload(2, 1, 1, 2, 2))

    # A finishes at 2 and 4. Transfers finish at 3 and 5.
    # B serves the first batch from 3 to 6 and the second from 6 to 9.
    assert result.makespan_seconds == 9
    assert result.mean_request_latency_seconds == result.mean_time_to_first_token_seconds == 7.5
    assert result.p95_request_latency_seconds == 9
    assert result.mean_time_per_output_token_seconds is None
    assert result.gpu_utilization == {"a": pytest.approx(4 / 9), "b": pytest.approx(6 / 9)}
    assert result.compute_bottleneck == "b"


def test_prefill_stream_matches_fill_plus_bottleneck_service(scenario):
    topology, model, allocation = scenario
    result = simulate_pipeline(allocation, topology, model, Workload(2, 1, 1, 3, 100))
    # The first pass takes 2 + 1 + 3 seconds. Then B finishes a batch every 3 seconds.
    assert result.makespan_seconds == 6 + 99 * 3
    assert result.output_tokens_per_second == pytest.approx(100 / 303)


def test_decode_waits_for_previous_pass_on_each_microbatch(scenario):
    topology, model, allocation = scenario
    result = simulate_pipeline(allocation, topology, model, Workload(2, 2, 1, 2, 2))

    # Prefill finishes at 6 and 9. Decode on A runs at 6–10 and 10–14.
    # After transfers, B decodes at 10.5–15.5 and 15.5–20.5.
    assert result.makespan_seconds == 20.5
    assert result.mean_request_latency_seconds == 18
    assert result.mean_time_per_output_token_seconds == 10.5


def test_slow_link_serializes_transfers_and_becomes_bottleneck(scenario):
    topology, model, allocation = scenario
    topology = replace(topology, links=(NetworkLink("a", "b", 16, 10),))
    result = simulate_pipeline(allocation, topology, model, Workload(2, 1, 1, 2, 2))

    # Transfers run at 2–13 and 13–24. The final GPU finishes at 27.
    assert result.makespan_seconds == 27
    assert result.communication_bottleneck == ("a", "b")
    utilization = result.link_utilization[("a", "b")]
    assert utilization == pytest.approx(22 / 27)
    assert utilization > max(result.gpu_utilization.values())


def test_replenishment_and_partial_batch_use_actual_batch_size(scenario):
    topology, model, _ = scenario
    allocation = Allocation(("a",), (2,))
    result = simulate_pipeline(allocation, topology, model, Workload(2, 1, 2, 1, 3))

    # Two requests finish at 8, and the waiting request runs from 8 to 12.
    assert result.makespan_seconds == 12
    assert result.mean_time_to_first_token_seconds == pytest.approx(28 / 3)
    assert result.p95_request_latency_seconds == 12
    assert result.output_tokens_per_second == pytest.approx(3 / 12)
    assert not result.used_extrapolated_compute


def test_p95_uses_request_count_and_compute_extrapolation_is_reported(scenario):
    topology, model, _ = scenario
    allocation = Allocation(("a",), (2,))
    result = simulate_pipeline(allocation, topology, model, Workload(2, 1, 19, 1, 20))

    # The nineteenth request completes with the first microbatch.
    assert result.p95_request_latency_seconds == 76
    assert result.makespan_seconds == 80
    assert result.used_extrapolated_compute


def test_pipeline_rejects_infeasible_allocation(scenario):
    topology, model, _ = scenario
    with pytest.raises(ValueError, match="Missing directed link"):
        simulate_pipeline(
            Allocation(("b", "a"), (1, 1)), topology, model, Workload(2, 1, 1, 1, 1)
        )
