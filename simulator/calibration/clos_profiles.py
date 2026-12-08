"""Fixed Helix-anchored compute proxies for the Clos experiments."""

from dataclasses import replace
from functools import cache
from pathlib import Path

from .data import build_gpu_profiles, read_gpu_observations
from ..config import GPU, ModelConfig

MODEL = ModelConfig(80, 70_000_000_000, 8192, 64, 8, 128, 2, 2, 2)
CAPACITY_GB = {"A100": 80, "H100": 80, "L4": 24, "T4": 16, "V100": 16}
SPEEDUPS = {"prefill": 2.0, "decode": 1.5}


@cache
def gpu_profiles(gpu_type: str):
    curves = build_gpu_profiles(read_gpu_observations(Path(__file__).with_name("gpu_profiles.csv")))
    if gpu_type in {"L4", "T4", "V100"}:
        key = (f"{gpu_type}-{CAPACITY_GB[gpu_type]}GB", "Llama-2-70B", "unspecified")
        return tuple(curves[(*key, phase)] for phase in SPEEDUPS)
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


def gpu(gpu_id: str, gpu_type: str, *, timing: str = "baseline") -> GPU:
    if gpu_type not in CAPACITY_GB:
        raise ValueError("Unknown GPU type")
    if timing not in {"baseline", "vidur"}:
        raise ValueError("Unknown timing model")
    if timing == "vidur" and gpu_type in {"A100", "H100"}:
        from .vidur_profiles import vidur_profiles
        profiles = vidur_profiles(gpu_type)
    else:
        profiles = gpu_profiles(gpu_type)
    capacity = CAPACITY_GB[gpu_type]
    return GPU(gpu_id, f"{gpu_type}-{capacity}GB", capacity * 1_000_000_000,
               *profiles, reserved_memory_bytes=2_000_000_000)
