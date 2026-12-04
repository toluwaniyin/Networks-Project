"""Deterministic synthetic inputs used by the Phase 6 experiments."""

from dataclasses import replace
from itertools import permutations

from ..config import GPU, ModelConfig, NetworkLink, Topology, Workload
from ..profiles import ComputeProfile, ProfilePoint

SEED = 1729
OPTIONAL_GPU = "gpu-c"

MODEL = ModelConfig(
    num_layers=6,
    total_parameters=500_000_000,
    hidden_dimension=2048,
    num_attention_heads=16,
    num_kv_heads=4,
    head_dimension=128,
    bytes_per_weight=2,
    bytes_per_activation=2,
    bytes_per_kv_element=2,
)
WORKLOAD = Workload(
    prompt_length=384,
    generation_length=16,
    microbatch_size=2,
    concurrent_microbatches=4,
    total_requests=32,
    random_seed=SEED,
)


def synthetic_gpu(gpu_id: str, speed: float, memory_bytes: int) -> GPU:
    """Create per-layer timings on a rectangular grid at a relative GPU speed."""
    batches = (1, 2, 4, 8)
    contexts = (16, 64, 128, 256, 512, 1024, 2048, 4096)
    prefill = tuple(
        ProfilePoint(batch, context, 1, (0.00010 + 0.000004 * batch * context) / speed)
        for batch in batches for context in contexts
    )
    decode = tuple(
        ProfilePoint(batch, context, 1, (0.00016 + 0.000025 * batch + 0.00000010 * batch * context) / speed)
        for batch in batches for context in contexts
    )
    source = "Phase 6 synthetic per-layer timing formulas"
    return GPU(gpu_id, f"synthetic-{gpu_id}", memory_bytes, ComputeProfile(source, prefill),
               ComputeProfile(source, decode), 32_000_000)


def optional_gpu_topology(
    *, bandwidth_gbps: float = 4.0, latency_us: float = 100.0, relative_speed: float = 1.8
) -> Topology:
    gpus = (
        synthetic_gpu("gpu-a", 1.0, 1_350_000_000),
        synthetic_gpu("gpu-b", 0.65, 850_000_000),
        synthetic_gpu(OPTIONAL_GPU, relative_speed, 780_000_000),
    )
    links = []
    for src, dst in permutations(gpus, 2):
        optional = OPTIONAL_GPU in (src.id, dst.id)
        links.append(NetworkLink(src.id, dst.id,
                                 bandwidth_gbps * 1e9 if optional else 6e9,
                                 latency_us * 1e-6 if optional else 100e-6))
    return Topology(gpus, tuple(links))


def without_optional(topology: Topology) -> Topology:
    return replace(
        topology,
        gpus=tuple(gpu for gpu in topology.gpus if gpu.id != OPTIONAL_GPU),
        links=tuple(link for link in topology.links
                    if OPTIONAL_GPU not in (link.source_gpu, link.destination_gpu)),
    )
