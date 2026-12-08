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


@dataclass(frozen=True)
class TokenComputeProfile:
    """Adapt a published total-token curve to the simulator's batch interface.

    The wrapped grid uses a singleton batch axis and stores total tokens on
    its context axis. Prefill flattens the batch into prompt tokens. Decode
    uses one token per request, so the cached context has no effect.
    """

    phase: str
    curve: ComputeProfile

    def __post_init__(self) -> None:
        if self.phase not in {"prefill", "decode"}:
            raise ValueError("Token compute profiles require a prefill or decode phase")
        if any(point.batch_size != 1 for point in self.curve.points):
            raise ValueError("Token compute profiles require a singleton batch axis at 1")

    @property
    def source(self) -> str:
        return self.curve.source

    def estimate_tokens(self, tokens: int, layers: int) -> ComputeEstimate:
        return self.curve.estimate(1, tokens, layers)

    def estimate(self, batch_size: int, context_length: int, layers: int) -> ComputeEstimate:
        if any(type(value) is not int or value < 1 for value in (batch_size, context_length)):
            raise ValueError("Batch size and context length must be positive integers")
        tokens = batch_size * context_length if self.phase == "prefill" else batch_size
        return self.estimate_tokens(tokens, layers)


@dataclass(frozen=True)
class OperatorComputeProfile:
    """Compose per-layer dense operators with separately measured attention."""

    phase: str
    dense: ComputeProfile
    attention: ComputeProfile

    def __post_init__(self):
        if self.phase not in {"prefill", "decode"}:
            raise ValueError("Operator profiles require a prefill or decode phase")

    def estimate(self, batch_size: int, context_length: int, layers: int) -> ComputeEstimate:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        return self.estimate_batch((context_length,) * batch_size, layers)

    def estimate_batch(self, contexts: tuple[int, ...], layers: int) -> ComputeEstimate:
        def attention_at(batch, context):
            low, high = self.attention._contexts[0], self.attention._contexts[-1]
            measured = self.attention.estimate(batch, min(high, max(low, context)), layers)
            return ComputeEstimate(measured.seconds, measured.extrapolated or not low <= context <= high)

        if not contexts or any(type(c) is not int or c < 1 for c in contexts):
            raise ValueError("Batch contexts must be positive integers")
        batch = len(contexts)
        if self.phase == "prefill":
            tokens = sum(contexts)
            limit = self.dense._contexts[-1]
            dense = self.dense.estimate(1, min(tokens, limit), layers)
            if tokens > limit:
                # Extrapolate at the maximum measured tokens/s instead of
                # extending the noisy slope between the last two measurements.
                dense = ComputeEstimate(dense.seconds * (tokens / limit), True)
            attention = tuple(attention_at(1, length) for length in contexts)
        else:
            dense = self.dense.estimate(1, batch, layers)
            # Simulator length includes the current input. Vidur's cache excludes it.
            cached = tuple(length - 1 for length in contexts)
            average = max(1, round(sum(cached) / batch))
            measured = attention_at(batch, average)
            attention = (ComputeEstimate(measured.seconds, measured.extrapolated or any(
                length < self.attention._contexts[0] or length > self.attention._contexts[-1]
                for length in cached
            )),)
        return ComputeEstimate(dense.seconds + sum(a.seconds for a in attention),
                               dense.extrapolated or any(a.extrapolated for a in attention))


def estimate_batch(profile, contexts: tuple[int, ...], layers: int, *, decode: bool) -> ComputeEstimate:
    if isinstance(profile, OperatorComputeProfile):
        return profile.estimate_batch(contexts, layers)
    if isinstance(profile, TokenComputeProfile):
        return profile.estimate_tokens(len(contexts) if decode else sum(contexts), layers)
    return profile.estimate(len(contexts), round(sum(contexts) / len(contexts)), layers)
