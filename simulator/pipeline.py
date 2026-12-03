"""Deterministic discrete-event scheduling for a single inference pipeline."""

from dataclasses import dataclass
from functools import cache
from heapq import heappop, heappush
from itertools import count

from .config import Allocation, ModelConfig, Topology, Workload
from .costs import (
    decode_activation_bytes,
    decode_compute_time,
    prefill_activation_bytes,
    prefill_compute_time,
    validate_allocation,
)


@dataclass(frozen=True)
class PipelineResult:
    """Request-weighted metrics for a complete run.

    Latency and time to first token include admission wait. P95 uses the
    nearest rank. Time per output token covers the interval after the first
    token and is undefined for a one-token generation. Utilization is busy
    time divided by makespan. Each bottleneck is the busiest resource in
    its category, with ties resolved in pipeline order.
    """

    allocation: Allocation
    makespan_seconds: float
    output_tokens_per_second: float
    requests_per_second: float
    mean_request_latency_seconds: float
    p95_request_latency_seconds: float
    mean_time_to_first_token_seconds: float
    mean_time_per_output_token_seconds: float | None
    gpu_utilization: dict[str, float]
    link_utilization: dict[tuple[str, str], float]
    compute_bottleneck: str
    communication_bottleneck: tuple[str, str] | None
    used_extrapolated_compute: bool


@dataclass
class _Resource:
    available_at: float = 0.0
    busy_seconds: float = 0.0

    def schedule(self, ready_at: float, duration: float) -> float:
        self.available_at = max(self.available_at, ready_at) + duration
        self.busy_seconds += duration
        return self.available_at


@dataclass
class _Microbatch:
    size: int
    tokens_generated: int = 0
    first_token_at: float = 0.0


def simulate_pipeline(
    allocation: Allocation, topology: Topology, model: ModelConfig, workload: Workload
) -> PipelineResult:
    """Run ready operations FIFO on each GPU and each directed link.

    All requests arrive at time zero. Admit microbatches in request order and
    refill a concurrency slot when its batch finishes. The last batch can be
    smaller. Prefill emits the first token. Each subsequent token requires a
    full decode pass, with context equal to prompt length plus emitted tokens.

    Links stay busy for their full modeled transfer time. GPUs and links can
    overlap, with no shared NIC or switch contention. Return-token transfer
    and per-request compute variation within a microbatch are ignored.
    """
    validate_allocation(allocation, topology, model, workload)
    gpus = tuple(topology.gpu(gpu_id) for gpu_id in allocation.gpu_ids)
    link_ids = tuple(zip(allocation.gpu_ids, allocation.gpu_ids[1:]))
    resources = [_Resource() for _ in range(2 * len(gpus) - 1)]
    last_operation = len(resources) - 1

    events: list[tuple[float, int, int, _Microbatch]] = []
    event_order = count()
    admitted_requests = 0
    used_extrapolation = False

    @cache
    def operation_seconds(operation: int, size: int, tokens_generated: int) -> float:
        nonlocal used_extrapolation
        stage = operation // 2
        if operation % 2:
            payload = (
                decode_activation_bytes(model, size) if tokens_generated
                else prefill_activation_bytes(model, size, workload.prompt_length)
            )
            return topology.transfer_seconds(*link_ids[stage], payload)

        gpu = gpus[stage]
        layers = allocation.layer_counts[stage]
        if tokens_generated:
            context = workload.prompt_length + tokens_generated
            estimate = decode_compute_time(gpu, size, context, layers)
        else:
            estimate = prefill_compute_time(gpu, size, workload.prompt_length, layers)
        used_extrapolation |= estimate.extrapolated
        return estimate.seconds

    def schedule(batch: _Microbatch, operation: int, ready_at: float) -> None:
        duration = operation_seconds(operation, batch.size, batch.tokens_generated)
        finished_at = resources[operation].schedule(ready_at, duration)
        heappush(events, (finished_at, next(event_order), operation, batch))

    def admit(ready_at: float) -> None:
        nonlocal admitted_requests
        size = min(workload.microbatch_size, workload.total_requests - admitted_requests)
        if size:
            admitted_requests += size
            schedule(_Microbatch(size), 0, ready_at)

    initial_batches = (
        workload.total_requests + workload.microbatch_size - 1
    ) // workload.microbatch_size
    for _ in range(min(workload.concurrent_microbatches, initial_batches)):
        admit(0.0)

    completed_requests = 0
    total_latency = total_ttft = total_decode_time = 0.0
    p95_rank = (95 * workload.total_requests + 99) // 100
    p95_latency = 0.0
    while events:
        finished_at, _, operation, batch = heappop(events)
        if operation < last_operation:
            schedule(batch, operation + 1, finished_at)
            continue

        batch.tokens_generated += 1
        if batch.tokens_generated == 1:
            batch.first_token_at = finished_at
        if batch.tokens_generated < workload.generation_length:
            schedule(batch, 0, finished_at)
            continue

        if completed_requests < p95_rank <= completed_requests + batch.size:
            p95_latency = finished_at
        completed_requests += batch.size
        total_latency += finished_at * batch.size
        total_ttft += batch.first_token_at * batch.size
        total_decode_time += (finished_at - batch.first_token_at) * batch.size
        admit(finished_at)

    makespan = finished_at
    gpu_utilization = {
        gpu.id: resource.busy_seconds / makespan
        for gpu, resource in zip(gpus, resources[::2], strict=True)
    }
    link_utilization = {
        link: resource.busy_seconds / makespan
        for link, resource in zip(link_ids, resources[1::2], strict=True)
    }
    decode_tokens = completed_requests * (workload.generation_length - 1)
    return PipelineResult(
        allocation=allocation,
        makespan_seconds=makespan,
        output_tokens_per_second=completed_requests * workload.generation_length / makespan,
        requests_per_second=completed_requests / makespan,
        mean_request_latency_seconds=total_latency / completed_requests,
        p95_request_latency_seconds=p95_latency,
        mean_time_to_first_token_seconds=total_ttft / completed_requests,
        mean_time_per_output_token_seconds=total_decode_time / decode_tokens if decode_tokens else None,
        gpu_utilization=gpu_utilization,
        link_utilization=link_utilization,
        compute_bottleneck=max(gpu_utilization, key=gpu_utilization.__getitem__),
        communication_bottleneck=max(link_utilization, key=link_utilization.__getitem__, default=None),
        used_extrapolated_compute=used_extrapolation,
    )
