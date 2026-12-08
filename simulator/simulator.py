"""Event simulation of fixed microbatches and one optional drain-and-switch."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
from heapq import heappop, heappush
from itertools import count
from math import ceil, isfinite
from random import Random
from statistics import mean
from typing import Callable

from .config import Allocation, ModelConfig, Topology
from .costs import validate_allocation
from .profiles import TokenComputeProfile, estimate_batch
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
    extrapolated_compute_calls: int = 0
    compute_calls: int = 0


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
    drain_aware: bool = False
    output_pool: tuple[int, ...] = ()


@dataclass(frozen=True)
class Departure:
    """A GPU leaves at ``at``; ``allocation`` replaces the pipeline after ``delay``.

    The delay covers searching for the replacement and loading its weights.
    """
    at: float
    gpu: str
    allocation: Allocation
    delay: float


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
    predicted_drain_penalty: float | None = None
    departed_at: float | None = None
    recovered_at: float | None = None
    restarted_requests: int = 0


def switching_savings(work: float, incumbent_rate: float, candidate_rate: float,
                      cost: float) -> float:
    return work * (1 / incumbent_rate - 1 / candidate_rate) - cost


def simulate_stream(allocation: Allocation, topology: Topology, model: ModelConfig,
                    requests: tuple[Request, ...], concurrency: int = 8, *,
                    deploy_at: float = 0, switch: SwitchPlan | None = None,
                    batch_size: int = 1, departure: Departure | None = None) -> StreamResult:
    """Schedule ready work FIFO. A prefill produces the first output token.

    The circuit approximation reserves every directed path edge for the same
    bottleneck-rate serialization interval. Propagation does not occupy edges.
    Reservations are in ready-event order and can cause head-of-line blocking.
    Admit up to batch_size queued requests whenever that group fits the free
    sequence slots. Dispatch partial groups immediately when the queue is short.
    Pack prompts and drop finished sequences at the end of each pipeline pass.

    If a departing GPU is in the current pipeline, its in-flight work and KV
    state are lost: active requests return to the front of the queue and
    restart from prefill once the replacement pipeline is ready.
    """
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError("Requests must be nonempty and IDs unique")
    if not isfinite(deploy_at) or deploy_at < 0 or concurrency < 1:
        raise ValueError("Invalid deployment time or concurrency")
    if batch_size not in (1, 2, 4, 8) or batch_size > concurrency:
        raise ValueError("Batch size must be 1, 2, 4 or 8 and fit the admission limit")
    if switch:
        positive = (switch.incumbent_rate, switch.candidate_rate, switch.expected_output)
        if (not isfinite(switch.ready_at) or switch.ready_at < deploy_at
                or not isfinite(switch.cost) or switch.cost < 0
                or any(not isfinite(value) or value <= 0 for value in positive)):
            raise ValueError("Invalid switch plan")
    if departure:
        if switch:
            raise ValueError("A run supports either a switch plan or a departure")
        if (not isfinite(departure.at) or departure.at < 0 or not isfinite(departure.delay)
                or departure.delay < 0 or departure.gpu in departure.allocation.gpu_ids):
            raise ValueError("Invalid departure")
    envelope = memory_envelope([(r.prompt, r.output) for r in requests], concurrency)
    validate_allocation(allocation, topology, model, envelope)
    if departure:
        validate_allocation(departure.allocation, topology, model, envelope)

    resources = defaultdict(_Resource)
    waiting = deque()
    active = {}
    completion, admission, first_token = {}, {}, {}
    order = count()
    events = []
    current = allocation
    deployed = False
    draining = False
    recovering = False
    epoch = 0
    departed = recovered = None
    restarted = 0
    arrived = 0
    decision = "dp_after_completion" if switch else None
    predicted = switched = drained = drain_penalty = None
    extrapolated = calls = 0

    def push(at, kind, data=None):
        heappush(events, (at, kind, next(order), data))

    # Event priority breaks ties in the heap. Arrivals, deployment and the
    # switch decision precede operation completions at the same timestamp.
    ARRIVAL, DEPLOY, DECIDE_SWITCH, OPERATION_DONE, SWITCH_READY, DEPART, RECOVER = range(7)
    for r in requests:
        push(r.arrival, ARRIVAL, r)
    push(deploy_at, DEPLOY)
    if switch:
        push(switch.ready_at, DECIDE_SWITCH)
    if departure:
        push(departure.at, DEPART)

    @cache
    def compile_operations(placement):
        operations = []
        activation_bits = 8 * model.hidden_dimension * model.bytes_per_activation
        for stage, (gpu_id, layers) in enumerate(zip(placement.gpu_ids, placement.layer_counts)):
            gpu = topology.gpu(gpu_id)
            fixed_decode = batch_size == 1 and isinstance(gpu.decode_profile, TokenComputeProfile)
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
    def estimate(gpu_id, layers, is_decode, contexts):
        gpu = topology.gpu(gpu_id)
        profile = gpu.decode_profile if is_decode else gpu.prefill_profile
        return estimate_batch(profile, contexts, layers, decode=is_decode)

    def schedule(batch, operation, generated, now):
        nonlocal extrapolated, calls
        if operation % 2:
            links, unit, propagation, occupancy = ops[operation]
            tokens = len(batch) if generated else sum(r.prompt for r in batch)
            finish = _reserve_path(links, now, unit * tokens + occupancy) + propagation
        else:
            resource, gpu, layers, decode = ops[operation]
            if generated and decode is not None:
                cost = decode
            else:
                contexts = tuple(r.prompt + generated for r in batch)
                cost = estimate(gpu.id, layers, bool(generated), contexts)
            extrapolated += cost.extrapolated
            calls += 1
            finish = resource.schedule(now, cost.seconds)
        push(finish, OPERATION_DONE, (batch, operation, generated, epoch))

    def estimate_drain_penalty(now):
        """Estimate capacity lost while admissions are paused for a drain.

        Each active request has more output to produce because its current pass
        has yet to complete. Sample empirical lengths conditional on exceeding
        its generated count. The residual decode passes exclude the current
        pass, which is already included in the forecast.
        """
        forecasts = []
        for finish, kind, _, data in events:
            if kind != OPERATION_DONE:
                continue
            batch, operation, generated, _ = data
            contexts = tuple(r.prompt + generated for r in batch)
            # Freeze the observed context and batch size for the forecast.
            decode_contexts = tuple(max(r.prompt + 1, c) for r, c in zip(batch, contexts))
            decode_pass = 0.
            unfinished_pass = finish - now
            for i, op in enumerate(ops):
                if i % 2:
                    _, unit, propagation, occupancy = op
                    decode_pass += len(batch) * unit + propagation + occupancy
                    if i > operation:
                        tokens = len(batch) if generated else sum(r.prompt for r in batch)
                        unfinished_pass += tokens * unit + propagation + occupancy
                else:
                    _, gpu, layers, _ = op
                    decode_pass += estimate(gpu.id, layers, True, decode_contexts).seconds
                    if i > operation:
                        unfinished_pass += estimate(gpu.id, layers, bool(generated), contexts).seconds
            remaining_passes = tuple(length - generated - 1 for length in switch.output_pool
                                     if length > generated)
            if not remaining_passes:
                remaining_passes = (max(0., switch.expected_output - generated - 1),)
            forecasts.extend((unfinished_pass, decode_pass, remaining_passes) for _ in batch)

        # Integrate free slots up to the last projected completion, capped by
        # unadmitted requests that could use them. Occupied slots still do useful
        # work. Divide slot-seconds by total slots to get equivalent time.
        pending = len(requests) - arrived + len(waiting)
        rng = Random(0)
        lost = []
        for _ in range(64):
            ends = sorted(unfinished + per_pass * rng.choice(remaining)
                          for unfinished, per_pass, remaining in forecasts)
            free = concurrency - len(ends)
            previous = 0.
            area = 0.
            for end in ends:
                area += (end - previous) * min(free, pending)
                previous = end
                free += 1
            lost.append(area / concurrency)
        return mean(lost)

    def candidate_available(now):
        return all(topology.is_available(gpu) and
                   (switch.available is None or gpu in switch.available(now))
                   for gpu in switch.allocation.gpu_ids)

    ops = compile_operations(current)
    while len(completion) < len(requests):
        now, kind, _, data = heappop(events)
        if kind == ARRIVAL:
            arrived += 1
            waiting.append(data)
        elif kind == DEPLOY:
            deployed = True
        elif kind == DECIDE_SWITCH:
            if switch.allocation == current:
                decision = "same_allocation"
            elif not candidate_available(now):
                decision = "unavailable"
            elif switch.candidate_rate <= switch.incumbent_rate:
                decision = "no_improvement"
            else:
                validate_allocation(switch.allocation, topology, model, envelope)
                # Only unadmitted requests can move to the new pipeline.
                unarrived = len(requests) - arrived
                if switch.drain_aware:
                    # Forecast all unadmitted lengths from the workload mean.
                    work = (len(waiting) + unarrived) * switch.expected_output
                    drain_penalty = estimate_drain_penalty(now)
                else:
                    # Preserve the original rule's exact lengths for requests
                    # already queued, and use the workload mean for future ones.
                    work = sum(r.output for r in waiting) + unarrived * switch.expected_output
                    drain_penalty = 0.
                predicted = switching_savings(work, switch.incumbent_rate, switch.candidate_rate,
                                              switch.cost + drain_penalty)
                draining = predicted > 0
                decision = "draining" if draining else "not_worthwhile"
        elif kind == SWITCH_READY:
            if candidate_available(now):
                current = switch.allocation
                ops = compile_operations(current)
                switched = now
                decision = "switched"
            else:
                decision = "unavailable"
            draining = False
        elif kind == DEPART:
            departed = now
            if departure.gpu in current.gpu_ids:
                # Operations already scheduled on the old pipeline become stale.
                epoch += 1
                lost = sorted(active.values(), key=lambda r: (r.arrival, r.id))
                waiting.extendleft(reversed(lost))
                restarted += len(lost)
                active.clear()
                for resource in resources.values():
                    resource.available_at = min(resource.available_at, now)
                recovering = True
                push(now + departure.delay, RECOVER)
        elif kind == RECOVER:
            current = departure.allocation
            ops = compile_operations(current)
            recovering = False
            recovered = now
        elif data[3] == epoch:
            batch, operation, generated, _ = data
            if operation + 1 < len(ops):
                schedule(batch, operation + 1, generated, now)
            else:
                generated += 1
                remaining = []
                for r in batch:
                    if generated == 1:
                        first_token.setdefault(r.id, now)
                    if generated < r.output:
                        remaining.append(r)
                    else:
                        completion[r.id] = now
                        del active[r.id]
                if remaining:
                    schedule(tuple(remaining), 0, generated, now)

        if draining and not active and drained is None:
            drained = now
            push(now + switch.cost, SWITCH_READY)
        # Coalesce same-time arrivals and admit partial batches without a timer.
        if deployed and not draining and not recovering and (not events or events[0][:2] > (now, DECIDE_SWITCH)):
            while waiting and len(active) < concurrency:
                size = min(batch_size, len(waiting))
                if size > concurrency - len(active):
                    break
                batch = tuple(waiting.popleft() for _ in range(size))
                for r in batch:
                    active[r.id] = r
                    admission[r.id] = now
                schedule(batch, 0, 0, now)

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
        max(link_util, key=link_util.get, default=None), bool(extrapolated), extrapolated, calls,
    )
    return StreamResult(metrics, completion, admission, first_token,
                        decision, predicted, switched, drained, drain_penalty,
                        departed, recovered, restarted)
