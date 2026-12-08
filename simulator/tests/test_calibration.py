from dataclasses import replace

import pytest

from simulator.calibration.clos_profiles import gpu_profiles
from simulator.calibration.data import GPUObservation, build_gpu_profiles
from simulator.profiles import TokenComputeProfile


def test_grid_fit_uses_layer_normalization_and_excludes_holdout():
    key = ("gpu", "model", "float16", "prefill")
    low = GPUObservation(key, 2, 128, None, 4, 0.04, "fit", "test")
    high = replace(low, context_length=512, seconds=0.16)
    holdout = replace(low, context_length=256, seconds=0.13, split="holdout")
    profile = build_gpu_profiles([low, high, holdout])[key]
    assert profile.estimate(2, 256, 2).seconds == pytest.approx(0.04)
    with pytest.raises(ValueError, match="both fit and holdout"):
        build_gpu_profiles([low, high, replace(low, split="holdout")])


def test_bundled_gpu_profiles_use_published_token_axis():
    prefill, decode = gpu_profiles("A100")
    h100_prefill, h100_decode = gpu_profiles("H100")
    assert isinstance(prefill, TokenComputeProfile)
    assert prefill.estimate(2, 250, 3).seconds == pytest.approx(0.012)
    assert decode.estimate(4, 128, 2) == decode.estimate(4, 512, 2)
    assert decode.estimate(1, 128, 2).extrapolated
    assert h100_prefill.estimate(2, 250, 3).seconds == pytest.approx(0.006)
    assert h100_decode.estimate(4, 128, 2).seconds == pytest.approx(
        decode.estimate(4, 128, 2).seconds / 1.5
    )
