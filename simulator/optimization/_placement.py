"""Memory feasibility and service demand shared by placement strategies."""

from heapq import heapify, heappop, heappush

from ..config import GPU, ModelConfig, NetworkLink, Topology, Workload
from ..costs import (
    decode_activation_bytes,
    decode_compute_time,
    gpu_memory_bytes,
    prefill_activation_bytes,
    prefill_compute_time,
)


def layer_capacities(topology: Topology, model: ModelConfig, workload: Workload) -> dict[str, int]:
    capacities = {}
    for gpu in topology.gpus:
        if not topology.is_available(gpu.id):
            capacities[gpu.id] = 0
            continue
        low, high = 0, model.num_layers
        while low < high:
            middle = (low + high + 1) // 2
            if gpu_memory_bytes(gpu, model, workload, middle) <= gpu.memory_capacity_bytes:
                low = middle
            else:
                high = middle - 1
        capacities[gpu.id] = low
    return capacities


def split_layers(
    capacities: tuple[int, ...], per_layer_seconds: tuple[float, ...], total_layers: int
) -> tuple[int, ...] | None:
    """Assign at least one layer per GPU, minimizing maximum stage service."""
    if not len(capacities) <= total_layers <= sum(capacities) or min(capacities) == 0:
        return None
    layers = [1] * len(capacities)
    available = [
        (2 * seconds, index)
        for index, seconds in enumerate(per_layer_seconds)
        if capacities[index] > 1
    ]
    heapify(available)
    for _ in range(total_layers - len(capacities)):
        _, index = heappop(available)
        layers[index] += 1
        if layers[index] < capacities[index]:
            heappush(available, ((layers[index] + 1) * per_layer_seconds[index], index))
    return tuple(layers)


def compute_service_seconds(gpu: GPU, workload: Workload, batch_size: int) -> float:
    """Compute demand per layer for a microbatch's full generation."""
    return prefill_compute_time(gpu, batch_size, workload.prompt_length, 1).seconds + sum(
        decode_compute_time(gpu, batch_size, workload.prompt_length + token, 1).seconds
        for token in range(1, workload.generation_length)
    )


def link_service_seconds(
    link: NetworkLink, model: ModelConfig, workload: Workload, batch_size: int
) -> float:
    """Link occupancy for a microbatch's full generation."""
    prefill = prefill_activation_bytes(model, batch_size, workload.prompt_length)
    if workload.generation_length == 1:
        return link.transfer_seconds(prefill)
    decode = decode_activation_bytes(model, batch_size)
    return link.transfer_seconds(prefill) + (
        workload.generation_length - 1
    ) * link.transfer_seconds(decode)
