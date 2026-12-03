"""Batch and context dependent timings for one forward pass."""
from bisect import bisect_right
from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class ProfilePoint:
    batch_size: int
    context_length: int
    layer_count: int
    execution_time_seconds: float

    def __post_init__(self):
        for value in (self.batch_size, self.context_length, self.layer_count):
            if type(value) is not int or value <= 0:
                raise ValueError("Profile dimensions must be positive integers")
        if not isfinite(self.execution_time_seconds) or self.execution_time_seconds <= 0:
            raise ValueError("Profile execution time must be positive and finite")


@dataclass(frozen=True)
class ComputeEstimate:
    seconds: float
    extrapolated: bool


def _bracket(axis: tuple[int, ...], value: int) -> tuple[int, int, float]:
    if len(axis) == 1:
        return axis[0], axis[0], 0.0
    index = max(1, min(bisect_right(axis, value), len(axis) - 1))
    low, high = axis[index - 1], axis[index]
    return low, high, (value - low) / (high - low)


@dataclass(frozen=True)
class ComputeProfile:
    source: str
    points: tuple[ProfilePoint, ...]
    _times: dict[tuple[int, int], float] = field(init=False, repr=False, compare=False)
    _batches: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _contexts: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        times = {
            (p.batch_size, p.context_length): p.execution_time_seconds / p.layer_count
            for p in self.points
        }
        batches = tuple(sorted({batch for batch, _ in times}))
        contexts = tuple(sorted({context for _, context in times}))
        if not self.source.strip() or not times:
            raise ValueError("A compute profile requires a source and timing points")
        if len(times) != len(self.points) or len(times) != len(batches) * len(contexts):
            raise ValueError("Profile points must form a complete grid without duplicates")
        object.__setattr__(self, "_times", times)
        object.__setattr__(self, "_batches", batches)
        object.__setattr__(self, "_contexts", contexts)

    def estimate(self, batch_size: int, context_length: int, layers: int) -> ComputeEstimate:
        for value in (batch_size, context_length, layers):
            if type(value) is not int or value <= 0:
                raise ValueError("Batch size, context length and layers must be positive integers")
        b0, b1, batch_fraction = _bracket(self._batches, batch_size)
        c0, c1, context_fraction = _bracket(self._contexts, context_length)
        low = self._times[b0, c0] + context_fraction * (
            self._times[b0, c1] - self._times[b0, c0]
        )
        high = self._times[b1, c0] + context_fraction * (
            self._times[b1, c1] - self._times[b1, c0]
        )
        seconds = layers * (low + batch_fraction * (high - low))
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("Compute extrapolation is nonpositive or nonfinite")
        extrapolated = (
            not self._batches[0] <= batch_size <= self._batches[-1]
            or not self._contexts[0] <= context_length <= self._contexts[-1]
        )
        return ComputeEstimate(seconds, extrapolated)
