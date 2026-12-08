"""Fixed Helix-anchored compute proxies for the Clos experiments."""

from dataclasses import replace
from functools import cache
from pathlib import Path

from .data import build_gpu_profiles, read_gpu_observations
from ..config import GPU, ModelConfig

MODEL = ModelConfig(80, 70_000_000_000, 8192, 64, 8, 128, 2, 2, 2)
SPEEDUPS = {"prefill": 2.0, "decode": 1.5}


@cache
def gpu_profiles(gpu_type: str):
    curves = build_gpu_profiles(read_gpu_observations(Path(__file__).with_name("gpu_profiles.csv")))
    result = []
    for phase, speedup in SPEEDUPS.items():
        profile = curves["A100-40GB", "Llama-2-70B", "unspecified", phase]
        factor = speedup if gpu_type == "H100" else 1.0
        result.append(replace(profile, curve=replace(
            profile.curve,
            source=f"Helix A100 40GB proxy divided by {factor:g} for {gpu_type} 80GB",
            points=tuple(replace(p, execution_time_seconds=p.execution_time_seconds / factor)
                         for p in profile.curve.points),
        )))
    return tuple(result)


def gpu(gpu_id: str, gpu_type: str) -> GPU:
    if gpu_type not in {"A100", "H100"}:
        raise ValueError("Unknown GPU type")
    return GPU(gpu_id, gpu_type + "-80GB", 80_000_000_000,
               *gpu_profiles(gpu_type), reserved_memory_bytes=2_000_000_000)
