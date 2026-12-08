"""Weight and KV-cache memory costs in bytes."""
from fractions import Fraction
from math import ceil

from .config import Allocation, GPU, ModelConfig, Topology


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


def gpu_memory_bytes(gpu: GPU, model: ModelConfig, memory: tuple[int, int], layers: int) -> int:
    active_requests, context_length = memory
    return (
        weight_bytes(model, layers)
        + kv_cache_bytes(model, active_requests, context_length, layers)
        + gpu.reserved_memory_bytes
    )


def validate_allocation(
    allocation: Allocation, topology: Topology, model: ModelConfig, memory: tuple[int, int]
) -> None:
    """Raise ValueError if contiguous stage counts cannot form a feasible pipeline."""
    if sum(allocation.layer_counts) != model.num_layers:
        raise ValueError("Layer counts must sum to the model layer count")

    for gpu_id, layers in zip(allocation.gpu_ids, allocation.layer_counts, strict=True):
        gpu = topology.gpu(gpu_id)
        if not topology.is_available(gpu_id):
            raise ValueError(f"GPU {gpu_id} is unavailable")
        required = gpu_memory_bytes(gpu, model, memory, layers)
        if required > gpu.memory_capacity_bytes:
            raise ValueError(f"GPU {gpu_id} needs {required} bytes, has {gpu.memory_capacity_bytes}")

    for source, destination in zip(allocation.gpu_ids, allocation.gpu_ids[1:]):
        if topology.link(source, destination) is None:
            raise ValueError(f"Missing directed link {source} -> {destination}")
