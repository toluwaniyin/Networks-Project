"""Read measured profiles and build simulator resources without GPU dependencies."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import linear_regression
from typing import Iterable

from ..config import GPU, NetworkLink, Topology
from ..profiles import ComputeProfile, ProfilePoint, TokenComputeProfile

GPU_FIELDS = (
    "gpu_type", "model", "precision", "phase", "batch_size", "context_length",
    "aggregate_tokens", "layer_count", "execution_time_seconds", "split", "source",
)
NETWORK_FIELDS = ("profile_id", "payload_bytes", "transfer_seconds", "split", "source")
ProfileKey = tuple[str, str, str, str]
GPUProfile = ComputeProfile | TokenComputeProfile


@dataclass(frozen=True)
class GPUObservation:
    key: ProfileKey
    batch_size: int | None
    context_length: int | None
    aggregate_tokens: int | None
    layer_count: int
    seconds: float
    split: str
    source: str


@dataclass(frozen=True)
class NetworkObservation:
    profile_id: str
    payload_bytes: int
    seconds: float
    split: str
    source: str


def _read_rows(path: str | Path, fields: tuple[str, ...]) -> Iterable[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in fields):
            raise ValueError(f"{path} requires columns {', '.join(fields)}")
        for row in reader:
            if None in row or any(row[field] is None for field in fields):
                raise ValueError(f"{path}:{reader.line_num} has a malformed row")
            if row["split"] not in {"fit", "holdout"} or not row["source"].strip():
                raise ValueError(f"{path}:{reader.line_num} requires a split and source")
            yield row


def read_gpu_observations(path: str | Path) -> list[GPUObservation]:
    observations = []
    for row in _read_rows(path, GPU_FIELDS):
        gpu, model, precision, phase = (row[field].strip() for field in GPU_FIELDS[:4])
        if not all((gpu, model, precision)) or phase not in {"prefill", "decode"}:
            raise ValueError("GPU observations require GPU type, model, precision, and valid phase")
        batch, context, tokens = (
            int(row[field]) if row[field] else None for field in GPU_FIELDS[4:7]
        )
        if tokens is None:
            if batch is None or context is None or min(batch, context) < 1:
                raise ValueError("Grid observations require positive batch size and context length")
        elif tokens < 1 or batch is not None or context is not None:
            raise ValueError("Aggregate observations require only a positive aggregate token count")
        layers = int(row["layer_count"])
        seconds = float(row["execution_time_seconds"])
        if layers < 1 or not isfinite(seconds) or seconds <= 0:
            raise ValueError("GPU layer count and execution time must be positive and finite")
        observations.append(GPUObservation(
            (gpu, model, precision, phase), batch, context, tokens,
            layers, seconds, row["split"], row["source"],
        ))
    return observations


def build_gpu_profiles(observations: Iterable[GPUObservation]) -> dict[ProfileKey, GPUProfile]:
    groups: dict[ProfileKey, list[GPUObservation]] = defaultdict(list)
    for row in observations:
        groups[row.key].append(row)

    profiles: dict[ProfileKey, GPUProfile] = {}
    for key, rows in groups.items():
        aggregate = rows[0].aggregate_tokens is not None
        if any((row.aggregate_tokens is not None) != aggregate for row in rows):
            raise ValueError(f"Cannot mix aggregate-token and batch/context observations for {key}")
        held_out = {
            (row.batch_size, row.context_length, row.aggregate_tokens, row.layer_count)
            for row in rows if row.split == "holdout"
        }
        points = []
        sources = set()
        for row in rows:
            if row.split != "fit":
                continue
            if (row.batch_size, row.context_length, row.aggregate_tokens, row.layer_count) in held_out:
                raise ValueError(f"GPU coordinate appears in both fit and holdout for {key}")
            if row.aggregate_tokens is not None:
                batch, context = 1, row.aggregate_tokens
            else:
                batch, context = row.batch_size, row.context_length
                assert batch is not None and context is not None
            points.append(ProfilePoint(batch, context, row.layer_count, row.seconds))
            sources.add(row.source)
        if not points:
            raise ValueError(f"No fit GPU observations for {key}")
        curve = ComputeProfile("; ".join(sorted(sources)), tuple(points))
        profiles[key] = TokenComputeProfile(key[-1], curve) if aggregate else curve
    return profiles


def read_network_observations(path: str | Path) -> list[NetworkObservation]:
    observations = []
    for row in _read_rows(path, NETWORK_FIELDS):
        profile_id = row["profile_id"].strip()
        payload = int(row["payload_bytes"])
        seconds = float(row["transfer_seconds"])
        if not profile_id or payload < 0 or not isfinite(seconds) or seconds <= 0:
            raise ValueError("Network observations require an ID, nonnegative payload, and positive time")
        observations.append(NetworkObservation(profile_id, payload, seconds, row["split"], row["source"]))
    return observations


def fit_network_profiles(observations: Iterable[NetworkObservation]) -> dict[str, tuple[float, float]]:
    """Fit seconds against payload bytes and return (bits/s, fixed seconds)."""
    groups: dict[str, list[NetworkObservation]] = defaultdict(list)
    for row in observations:
        groups[row.profile_id].append(row)

    profiles = {}
    for name, rows in groups.items():
        fit = [row for row in rows if row.split == "fit"]
        sizes = {row.payload_bytes for row in fit}
        if len(sizes) < 2:
            raise ValueError(f"{name} requires distinct fit payloads")
        if any(row.payload_bytes in sizes for row in rows if row.split == "holdout"):
            raise ValueError(f"Payload appears in both fit and holdout for {name}")
        slope, intercept = linear_regression(
            [row.payload_bytes for row in fit], [row.seconds for row in fit]
        )
        if slope <= 0 or intercept < 0:
            raise ValueError(f"{name} has a nonphysical linear fit")
        profiles[name] = (8 / slope, intercept)
    return profiles


def load_calibrated_topology(path: str | Path) -> Topology:
    """Resolve named GPU and link profiles relative to a calibrated scenario JSON."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    compute = build_gpu_profiles(read_gpu_observations(path.parent / data["gpu_profiles"]))
    network = fit_network_profiles(read_network_observations(path.parent / data["network_profiles"]))
    gpus = []
    for entry in data["gpus"]:
        key = entry["gpu_type"], data["profile_model"], data["precision"]
        gpus.append(GPU(
            id=entry["id"], gpu_type=entry["gpu_type"], memory_capacity_bytes=entry["memory_capacity_bytes"],
            prefill_profile=compute[(*key, "prefill")], decode_profile=compute[(*key, "decode")],
            reserved_memory_bytes=entry.get("reserved_memory_bytes", 0),
        ))
    links = tuple(
        NetworkLink(entry["source_gpu"], entry["destination_gpu"], *network[entry["profile_id"]])
        for entry in data["links"]
    )
    return Topology(tuple(gpus), links)
