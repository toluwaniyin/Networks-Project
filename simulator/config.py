

from __future__ import annotations
"""Configuration objects and loading for a simulator scenario."""
import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .topology import Edge, PhysicalLink

from .profiles import ComputeProfile, ProfilePoint, TokenComputeProfile


def _check_integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class GPU:
    id: str
    gpu_type: str
    memory_capacity_bytes: int
    prefill_profile: ComputeProfile | TokenComputeProfile
    decode_profile: ComputeProfile | TokenComputeProfile
    reserved_memory_bytes: int = 0

    def __post_init__(self):
        if not self.id.strip() or not self.gpu_type.strip():
            raise ValueError("GPU ID and type must be nonempty")
        _check_integer("memory_capacity_bytes", self.memory_capacity_bytes)
        _check_integer("reserved_memory_bytes", self.reserved_memory_bytes, 0)
        if self.reserved_memory_bytes > self.memory_capacity_bytes:
            raise ValueError("Reserved memory exceeds capacity")


@dataclass(frozen=True)
class NetworkLink:
    source_gpu: str
    destination_gpu: str
    bandwidth_bits_per_second: float
    latency_seconds: float

    def __post_init__(self):
        if self.source_gpu == self.destination_gpu:
            raise ValueError("A network link must connect distinct GPUs")
        if not isfinite(self.bandwidth_bits_per_second) or self.bandwidth_bits_per_second <= 0:
            raise ValueError("Link bandwidth must be positive and finite")
        if not isfinite(self.latency_seconds) or self.latency_seconds < 0:
            raise ValueError("Link latency must be nonnegative and finite")

    def transfer_seconds(self, payload_bytes: int) -> float:
        _check_integer("payload_bytes", payload_bytes, 0)
        return self.latency_seconds + 8 * payload_bytes / self.bandwidth_bits_per_second


@dataclass(frozen=True)
class Topology:
    gpus: tuple[GPU, ...]
    links: tuple[NetworkLink, ...]
    available_gpu_ids: frozenset[str] | None = None
    physical_links: dict[Edge, PhysicalLink] = field(default_factory=dict)
    physical_paths: dict[Edge, tuple[Edge, ...]] = field(default_factory=dict)
    rack_by_gpu: dict[str, int] = field(default_factory=dict)
    _gpus: dict[str, GPU] = field(init=False, repr=False, compare=False)
    _links: dict[tuple[str, str], NetworkLink] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        gpus = {gpu.id: gpu for gpu in self.gpus}
        links = {(link.source_gpu, link.destination_gpu): link for link in self.links}
        if len(gpus) != len(self.gpus) or len(links) != len(self.links):
            raise ValueError("Duplicate GPU ID or directed link")
        if any(source not in gpus or destination not in gpus for source, destination in links):
            raise ValueError("Link endpoint is absent from topology")
        if self.available_gpu_ids is not None and not self.available_gpu_ids <= gpus.keys():
            raise ValueError("Available GPU is absent from topology")
        object.__setattr__(self, "_gpus", gpus)
        object.__setattr__(self, "_links", links)

    def is_available(self, gpu_id: str) -> bool:
        return gpu_id in self._gpus and (
            self.available_gpu_ids is None or gpu_id in self.available_gpu_ids
        )

    def gpu(self, gpu_id: str) -> GPU:
        if gpu_id not in self._gpus:
            raise ValueError(f"Unknown GPU {gpu_id}")
        return self._gpus[gpu_id]

    def link(self, source: str, destination: str) -> NetworkLink | None:
        return self._links.get((source, destination))

    def transfer_seconds(self, source: str, destination: str, payload_bytes: int) -> float:
        link = self.link(source, destination)
        if link is None:
            raise ValueError(f"Missing directed link {source} -> {destination}")
        return link.transfer_seconds(payload_bytes)


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    total_parameters: int
    hidden_dimension: int
    num_attention_heads: int
    num_kv_heads: int
    head_dimension: int
    bytes_per_weight: float
    bytes_per_activation: int
    bytes_per_kv_element: int

    def __post_init__(self):
        for name in (
            "num_layers", "total_parameters", "hidden_dimension",
            "num_attention_heads", "num_kv_heads", "head_dimension",
            "bytes_per_activation", "bytes_per_kv_element",
        ):
            _check_integer(name, getattr(self, name))
        if self.num_attention_heads % self.num_kv_heads:
            raise ValueError("Attention heads must be divisible by KV heads")
        if not isfinite(self.bytes_per_weight) or self.bytes_per_weight <= 0:
            raise ValueError("Bytes per weight must be positive and finite")


@dataclass(frozen=True)
class Workload:
    prompt_length: int
    generation_length: int
    microbatch_size: int
    concurrent_microbatches: int
    total_requests: int
    random_seed: int = 0

    def __post_init__(self):
        for name in (
            "prompt_length", "generation_length", "microbatch_size",
            "concurrent_microbatches", "total_requests",
        ):
            _check_integer(name, getattr(self, name))
        _check_integer("random_seed", self.random_seed, 0)

    @property
    def peak_active_requests(self) -> int:
        return min(self.total_requests, self.microbatch_size * self.concurrent_microbatches)

    @property
    def max_context_length(self) -> int:
        return self.prompt_length + self.generation_length


@dataclass(frozen=True)
class Allocation:
    gpu_ids: tuple[str, ...]
    layer_counts: tuple[int, ...]

    def __post_init__(self):
        if not self.gpu_ids or len(self.gpu_ids) != len(self.layer_counts):
            raise ValueError("Each pipeline stage must have a GPU and a layer count")
        if len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("Pipeline GPUs must be unique")
        for count in self.layer_counts:
            _check_integer("assigned layers", count)


def load_topology(path: str | Path) -> Topology:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    gpus = []
    for entry in data["gpus"]:
        for phase in ("prefill_profile", "decode_profile"):
            profile = entry[phase]
            entry[phase] = ComputeProfile(
                source=profile["source"],
                points=tuple(ProfilePoint(**point) for point in profile["points"]),
            )
        gpus.append(GPU(**entry))
    return Topology(tuple(gpus), tuple(NetworkLink(**link) for link in data["links"]))


def load_workload(path: str | Path) -> tuple[ModelConfig, Workload]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig(**data["model"]), Workload(**data["workload"])
