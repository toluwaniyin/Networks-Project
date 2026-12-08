"""Paired token-length samples and independent seeded arrival streams."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .config import _check_integer


@dataclass(frozen=True)
class Request:
    id: int
    arrival: float
    prompt: int
    output: int

    def __post_init__(self):
        _check_integer("request ID", self.id, 0)
        _check_integer("prompt tokens", self.prompt)
        _check_integer("output tokens", self.output)
        if not isfinite(self.arrival) or self.arrival < 0:
            raise ValueError("Arrival must be finite and nonnegative")


def sample_requests(pairs, count: int, *, seed: int,
                    arrival_rate: float | None = None) -> tuple[Request, ...]:
    if count < 1 or not len(pairs):
        raise ValueError("A positive sample count and a nonempty pool are required")
    if arrival_rate is not None and (not isfinite(arrival_rate) or arrival_rate <= 0):
        raise ValueError("Arrival rate must be finite and positive")
    lengths = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    indices = lengths.integers(len(pairs), size=count)
    arrivals = (np.zeros(count) if arrival_rate is None else np.cumsum(
        np.random.default_rng(seed).exponential(scale=1 / arrival_rate, size=count)
    ))
    return tuple(Request(i, float(t), *map(int, pairs[j]))
                 for i, (t, j) in enumerate(zip(arrivals, indices, strict=True)))


def memory_envelope(pairs, concurrency: int) -> tuple[int, int]:
    """Return the active-request count and maximum context used for KV reservation."""
    _check_integer("concurrency", concurrency)
    return concurrency, max(p + g for p, g in pairs)
