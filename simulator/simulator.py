"""Event simulation of individual requests and one optional drain-and-switch."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from heapq import heappop, heappush
from itertools import count
from math import ceil, isfinite
from statistics import mean
from typing import Callable

from .config import Allocation, ModelConfig, Topology
from .costs import validate_allocation
from .profiles import TokenComputeProfile
from .workloads import Request, memory_envelope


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


@dataclass(frozen=True)
class SwitchPlan:
    ready_at: float
    allocation: Allocation
    incumbent_rate: float
    candidate_rate: float
    expected_output: float
    cost: float
    available: Callable[[float], frozenset[str]] | None = None


@dataclass(frozen=True)
class StreamResult:
    metrics: PipelineResult
    completion: dict[int, float]
    admission: dict[int, float]
    first_token: dict[int, float]
    decision: str | None
    predicted_savings: float | None
    switch_at: float | None
    drained_at: float | None


def switching_savings(work: float, incumbent_rate: float, candidate_rate: float,
                      cost: float) -> float:
    return work * (1 / incumbent_rate - 1 / candidate_rate) - cost


def simulate_stream(allocation: Allocation, topology: Topology, model: ModelConfig,
                    requests: tuple[Request, ...], concurrency: int = 8, *,
                    deploy_at: float = 0, switch: SwitchPlan | None = None) -> StreamResult:
    """Schedule ready work FIFO. A prefill produces the first output token.

    The circuit approximation reserves every directed path edge for the same
    bottleneck-rate serialization interval. Propagation does not occupy edges.
    Reservations are in ready-event order and can cause head-of-line blocking.
    """
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError("Requests must be nonempty and IDs unique")
    if not isfinite(deploy_at) or deploy_at < 0 or concurrency < 1:
        raise ValueError("Invalid deployment time or concurrency")
    if switch:
        positive = (switch.incumbent_rate, switch.candidate_rate, switch.expected_output)
        if (not isfinite(switch.ready_at) or switch.ready_at < deploy_at
                or not isfinite(switch.cost) or switch.cost < 0
                or any(not isfinite(value) or value <= 0 for value in positive)):
            raise ValueError("Invalid switch plan")
    envelope = memory_envelope([(r.prompt, r.output) for r in requests], concurrency)
    validate_allocation(allocation, topology, model, envelope)

    resources = defaultdict(_Resource)
    waiting = deque()
    active = {}
    completion, admission, first_token = {}, {}, {}
    order = count()
    events = []
    current = allocation
    ops = ()
    deployed = False
    draining = False
    arrived = 0
    decision = "dp_after_completion" if switch else None
    predicted = switched = drained = None
    extrapolated = False

    def push(at, kind, data=None):
        heappush(events, (at, kind, next(order), data))

    # Arrival and control precede same-time completions and admission.
    for r in requests:
        push(r.arrival, 0, r)
    push(deploy_at, 1)
    if switch:
        push(switch.ready_at, 2)

    @cache
    def compile_operations(placement):
        operations = []
        activation_bits = 8 * model.hidden_dimension * model.bytes_per_activation
        for stage, (gpu_id, layers) in enumerate(zip(placement.gpu_ids, placement.layer_counts)):
            gpu = topology.gpu(gpu_id)
            fixed_decode = isinstance(gpu.decode_profile, TokenComputeProfile)
            decode = gpu.decode_profile.estimate(1, 1, layers) if fixed_decode else None
            operations.append((resources[gpu_id], gpu, layers, decode))
            if stage + 1 < len(placement.gpu_ids):
                edge = gpu_id, placement.gpu_ids[stage + 1]
                logical = topology.link(*edge)
                physical = topology.physical_paths.get(edge)
                latency = logical.latency_seconds
                operations.append((tuple(resources[e] for e in (physical or (edge,))),
                                   activation_bits / logical.bandwidth_bits_per_second,
                                   latency if physical else 0., 0. if physical else latency))
        return tuple(operations)

    @cache
    def estimate(gpu_id, layers, generated, context):
        gpu = topology.gpu(gpu_id)
        profile = gpu.decode_profile if generated else gpu.prefill_profile
        return profile.estimate(1, context, layers)

    def schedule(r, operation, generated, now):
        nonlocal extrapolated
        if operation % 2:
            links, unit, propagation, occupancy = ops[operation]
            duration = (unit if generated else unit * r.prompt) + occupancy
            finish = _reserve_path(links, now, duration) + propagation
        else:
            resource, gpu, layers, decode = ops[operation]
            cost = decode if generated and decode is not None else estimate(
                gpu.id, layers, bool(generated), r.prompt + generated
            )
            extrapolated |= cost.extrapolated
            finish = resource.schedule(now, cost.seconds)
        push(finish, 3, (r, operation, generated))

    def candidate_available(now):
        return all(topology.is_available(gpu) and
                   (switch.available is None or gpu in switch.available(now))
                   for gpu in switch.allocation.gpu_ids)

    ops = compile_operations(current)
    while len(completion) < len(requests):
        now, kind, _, data = heappop(events)
        if kind == 0:
            arrived += 1
            waiting.append(data)
        elif kind == 1:
            deployed = True
        elif kind == 2:
            if switch.allocation == current:
                decision = "same_allocation"
            elif not candidate_available(now):
                decision = "unavailable"
            elif switch.candidate_rate <= switch.incumbent_rate:
                decision = "no_improvement"
            else:
                validate_allocation(switch.allocation, topology, model, envelope)
                # Admitted requests will finish on the old pipeline.
                work = sum(r.output for r in waiting) + (len(requests) - arrived) * switch.expected_output
                predicted = switching_savings(work, switch.incumbent_rate, switch.candidate_rate, switch.cost)
                draining = predicted > 0
                decision = "draining" if draining else "not_worthwhile"
        elif kind == 4:
            if candidate_available(now):
                current = switch.allocation
                ops = compile_operations(current)
                switched = now
                decision = "switched"
            else:
                decision = "unavailable"
            draining = False
        else:
            r, operation, generated = data
            if operation + 1 < len(ops):
                schedule(r, operation + 1, generated, now)
            else:
                generated += 1
                if generated == 1:
                    first_token[r.id] = now
                if generated < r.output:
                    schedule(r, 0, generated, now)
                else:
                    completion[r.id] = now
                    del active[r.id]

        if draining and not active and drained is None:
            drained = now
            push(now + switch.cost, 4)
        # Form no batches. Keep same-time arrivals/control ahead of dispatch.
        if deployed and not draining and (not events or events[0][:2] > (now, 2)):
            while waiting and len(active) < concurrency:
                r = waiting.popleft()
                active[r.id] = r
                admission[r.id] = now
                schedule(r, 0, 0, now)

    makespan = max(completion.values())
    latency = sorted(completion[r.id] - r.arrival for r in requests)
    outputs = sum(r.output for r in requests)
    gpu_util = {key: res.busy_seconds / makespan for key, res in resources.items()
                if isinstance(key, str)}
    link_util = {key: res.busy_seconds / makespan for key, res in resources.items()
                 if isinstance(key, tuple)}
    decode = sum(completion[r.id] - first_token[r.id] for r in requests)
    metrics = PipelineResult(
        allocation, makespan, outputs / makespan, len(requests) / makespan,
        mean(latency), latency[ceil(.95 * len(latency)) - 1],
        mean(first_token[r.id] - r.arrival for r in requests),
        decode / (outputs - len(requests)) if outputs > len(requests) else None,
        gpu_util, link_util, max(gpu_util, key=gpu_util.get),
        max(link_util, key=link_util.get, default=None), extrapolated,
    )
    return StreamResult(metrics, completion, admission, first_token,
                        decision, predicted, switched, drained)
