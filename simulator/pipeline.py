"""Deterministic discrete-event scheduling for inference pipelines and independent replicas."""

from dataclasses import dataclass, replace
from functools import cache
from heapq import heappop, heappush
from itertools import count
from typing import Generic, TypeVar

from .config import Allocation, ModelConfig, Topology, Workload
from .costs import (
    decode_activation_bytes,
    decode_compute_time,
    prefill_activation_bytes,
    prefill_compute_time,
    gpu_memory_bytes,
    validate_allocation,
)

from .profiles import ComputeEstimate


Placement = TypeVar("Placement", Allocation, tuple[str, ...])


@dataclass(frozen=True)
class _SimulationResult(Generic[Placement]):
    """Request-weighted metrics for a complete run.

    Latency and time to first token include admission wait. P95 uses the
    nearest rank. Time per output token covers the interval after the first
    token and is undefined for a one-token generation. Utilization is busy
    time divided by makespan. Each bottleneck is the busiest resource in
    its category, with ties resolved in pipeline order.
    """

    allocation: Placement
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


class PipelineResult(_SimulationResult[Allocation]):
    """Metrics for one pipeline allocation."""


class ReplicaResult(_SimulationResult[tuple[str, ...]]):
    """Metrics for the GPU IDs hosting independent model copies."""


@dataclass
class _Resource:
    available_at: float = 0.0
    busy_seconds: float = 0.0

    def schedule(self, ready_at: float, duration: float) -> float:
        self.available_at = max(self.available_at, ready_at) + duration
        self.busy_seconds += duration
        return self.available_at


def _reserve_path(resources: tuple[_Resource, ...], ready: float, duration: float) -> float:
    """Reserve a common serialization interval on every directed path link."""
    start = ready
    for resource in resources:
        if resource.available_at > start:
            start = resource.available_at
    finish = start + duration
    for resource in resources:
        resource.available_at = finish
        resource.busy_seconds += duration
    return finish


@dataclass
class _Microbatch:
    size: int
    path: int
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

    On a Clos topology, transfers share directed physical resources through
    circuit reservations during serialization. Legacy logical links are busy
    for the full transfer duration. Return-token transfer and variation within
    a microbatch are ignored.
    """
    validate_allocation(allocation, topology, model, workload)
    return _simulate((allocation,), topology, model, workload, PipelineResult, allocation)


def simulate_replicas(
    topology: Topology, model: ModelConfig, workload: Workload
) -> ReplicaResult | None:
    """Run independent full-model replicas with a shared FIFO request queue.

    Each replica holds at most one microbatch. Among idle replicas, choose
    the shortest predicted full-generation time for that batch, breaking ties
    by GPU ID. Apply the workload concurrency limit across the entire pool.
    """
    local_workload = replace(workload, concurrent_microbatches=1)
    gpu_ids = tuple(sorted(
        gpu.id for gpu in topology.gpus
        if topology.is_available(gpu.id)
        and gpu_memory_bytes(gpu, model, local_workload, model.num_layers)
        <= gpu.memory_capacity_bytes
    ))
    if not gpu_ids:
        return None
    paths = tuple(Allocation((gpu_id,), (model.num_layers,)) for gpu_id in gpu_ids)
    return _simulate(paths, topology, model, workload, ReplicaResult, gpu_ids)


Result = TypeVar("Result", PipelineResult, ReplicaResult)


def _simulate(
    paths: tuple[Allocation, ...],
    topology: Topology,
    model: ModelConfig,
    workload: Workload,
    result_type: type[Result],
    placement: Allocation | tuple[str, ...],
) -> Result:
    replicas = result_type is ReplicaResult
    operations: list[list[str | tuple[str, str]]] = []
    resources: dict[str | tuple[str, str], _Resource] = {}
    for path in paths:
        pipeline: list[str | tuple[str, str]] = [path.gpu_ids[0]]
        for source, destination in zip(path.gpu_ids, path.gpu_ids[1:]):
            pipeline.extend(((source, destination), destination))
        operations.append(pipeline)
        for key in pipeline:
            physical = topology.physical_paths.get(key)
            if physical:
                for edge in physical:
                    resources.setdefault(edge, _Resource())
            else:
                resources.setdefault(key, _Resource())

    events: list[tuple[float, int, int, _Microbatch]] = []
    event_order = count()
    admitted_requests = 0
    idle_paths = set(range(len(paths)))
    used_extrapolation = False

    @cache
    def operation_cost(path: int, operation: int, size: int, tokens_generated: int) -> ComputeEstimate:
        resource = operations[path][operation]
        if isinstance(resource, tuple):
            payload = (
                decode_activation_bytes(model, size) if tokens_generated
                else prefill_activation_bytes(model, size, workload.prompt_length)
            )
            return ComputeEstimate(topology.transfer_seconds(*resource, payload), False)

        gpu = topology.gpu(resource)
        layers = paths[path].layer_counts[operation // 2]
        if tokens_generated:
            context = workload.prompt_length + tokens_generated
            return decode_compute_time(gpu, size, context, layers)
        return prefill_compute_time(gpu, size, workload.prompt_length, layers)

    @cache
    def replica_seconds(path: int, size: int) -> float:
        return sum(
            operation_cost(path, 0, size, tokens).seconds
            for tokens in range(workload.generation_length)
        )

    def schedule(batch: _Microbatch, operation: int, ready_at: float) -> None:
        nonlocal used_extrapolation
        cost = operation_cost(batch.path, operation, batch.size, batch.tokens_generated)
        used_extrapolation |= cost.extrapolated
        key = operations[batch.path][operation]
        physical = topology.physical_paths.get(key)
        if physical:
            latency = topology.link(*key).latency_seconds
            finished_at = _reserve_path(tuple(resources[edge] for edge in physical),
                                        ready_at, cost.seconds - latency) + latency
        else:
            finished_at = resources[key].schedule(ready_at, cost.seconds)
        heappush(events, (finished_at, next(event_order), operation, batch))

    def admit(ready_at: float) -> None:
        nonlocal admitted_requests
        size = min(workload.microbatch_size, workload.total_requests - admitted_requests)
        if size:
            path = 0
            if replicas:
                path = min(idle_paths, key=lambda index: (replica_seconds(index, size), index))
                idle_paths.remove(path)
            admitted_requests += size
            schedule(_Microbatch(size, path), 0, ready_at)

    initial_batches = (
        workload.total_requests + workload.microbatch_size - 1
    ) // workload.microbatch_size
    initial_slots = min(workload.concurrent_microbatches, initial_batches)
    if replicas:
        initial_slots = min(initial_slots, len(paths))
    for _ in range(initial_slots):
        admit(0.0)

    completed_requests = 0
    total_latency = total_ttft = total_decode_time = 0.0
    p95_rank = (95 * workload.total_requests + 99) // 100
    p95_latency = 0.0
    while events:
        finished_at, _, operation, batch = heappop(events)
        if operation + 1 < len(operations[batch.path]):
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
        if replicas:
            idle_paths.add(batch.path)
        admit(finished_at)

    makespan = finished_at
    gpu_utilization = {
        key: resource.busy_seconds / makespan
        for key, resource in resources.items() if isinstance(key, str)
    }
    link_utilization = {
        key: resource.busy_seconds / makespan
        for key, resource in resources.items() if isinstance(key, tuple)
    }
    decode_tokens = completed_requests * (workload.generation_length - 1)
    return result_type(
        allocation=placement,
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
