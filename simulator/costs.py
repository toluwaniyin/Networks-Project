"""Compute, activation and memory costs in seconds and bytes."""
from fractions import Fraction
from math import ceil

from .config import Allocation, GPU, ModelConfig, Topology, Workload
from .profiles import ComputeEstimate


def prefill_compute_time(
    gpu: GPU, batch_size: int, prompt_length: int, layers: int
) -> ComputeEstimate:
    return gpu.prefill_profile.estimate(batch_size, prompt_length, layers)


def decode_compute_time(
    gpu: GPU, batch_size: int, context_length: int, layers: int
) -> ComputeEstimate:
    return gpu.decode_profile.estimate(batch_size, context_length, layers)


def prefill_activation_bytes(model: ModelConfig, batch_size: int, prompt_length: int) -> int:
    return decode_activation_bytes(model, batch_size) * prompt_length


def decode_activation_bytes(model: ModelConfig, batch_size: int) -> int:
    return batch_size * model.hidden_dimension * model.bytes_per_activation


def kv_cache_bytes(
    model: ModelConfig, active_requests: int, context_length: int, layers: int
) -> int:
    return (
        2 * active_requests * context_length * layers
        * model.num_kv_heads * model.head_dimension * model.bytes_per_kv_element
    )


def weight_bytes(model: ModelConfig, layers: int) -> int:
    bytes_per_weight = Fraction(str(model.bytes_per_weight))
    return ceil(model.total_parameters * bytes_per_weight * layers / model.num_layers)


def gpu_memory_bytes(gpu: GPU, model: ModelConfig, workload: Workload, layers: int) -> int:
    return (
        weight_bytes(model, layers)
        + kv_cache_bytes(model, workload.peak_active_requests, workload.max_context_length, layers)
        + gpu.reserved_memory_bytes
    )


def validate_allocation(
    allocation: Allocation, topology: Topology, model: ModelConfig, workload: Workload
) -> None:
    """Raise ValueError if contiguous stage counts cannot form a feasible pipeline."""
    if sum(allocation.layer_counts) != model.num_layers:
        raise ValueError("Layer counts must sum to the model layer count")

    for gpu_id, layers in zip(allocation.gpu_ids, allocation.layer_counts, strict=True):
        gpu = topology.gpu(gpu_id)
        if not topology.is_available(gpu_id):
            raise ValueError(f"GPU {gpu_id} is unavailable")
        required = gpu_memory_bytes(gpu, model, workload, layers)
        if required > gpu.memory_capacity_bytes:
            raise ValueError(f"GPU {gpu_id} needs {required} bytes, has {gpu.memory_capacity_bytes}")

    for source, destination in zip(allocation.gpu_ids, allocation.gpu_ids[1:]):
        if topology.link(source, destination) is None:
            raise ValueError(f"Missing directed link {source} -> {destination}")
