"""Small synthetic Clos fixture shared by validation and unit tests."""

from ..config import GPU, ModelConfig
from ..profiles import ComputeProfile, ProfilePoint
from ..topology import clos

PROFILE = ComputeProfile("test", (ProfilePoint(1, 1, 1, .01),))
MODEL = ModelConfig(4, 400, 64, 4, 2, 16, 2, 2, 2)


def fabric(**kwargs):
    gpus = tuple(GPU(f"g{i}", "test", 10_000, PROFILE, PROFILE) for i in range(24))
    return clos(gpus, **kwargs)
