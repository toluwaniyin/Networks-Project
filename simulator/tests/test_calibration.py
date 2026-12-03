from dataclasses import replace
from pathlib import Path

import pytest

from simulator.calibration.data import (
    GPUObservation,
    NetworkObservation,
    build_gpu_profiles,
    fit_network_profiles,
    load_calibrated_topology,
)
from simulator.calibration.validate import validate_profiles
from simulator.config import Allocation, load_workload
from simulator.pipeline import simulate_pipeline
from simulator.profiles import TokenComputeProfile

CALIBRATION = Path(__file__).resolve().parents[1] / "calibration"


def test_grid_fit_uses_layer_normalization_and_excludes_holdout():
    key = ("gpu", "model", "float16", "prefill")
    low = GPUObservation(key, 2, 128, None, 4, 0.04, "fit", "test")
    high = replace(low, context_length=512, seconds=0.16)
    holdout = replace(low, context_length=256, seconds=0.13, split="holdout")
    profile = build_gpu_profiles([low, high, holdout])[key]
    assert profile.estimate(2, 256, 2).seconds == pytest.approx(0.04)
    with pytest.raises(ValueError, match="both fit and holdout"):
        build_gpu_profiles([low, high, replace(low, split="holdout")])


def test_network_fits_units_and_rejects_leakage():
    first = NetworkObservation("network", 10, 0.00201, "fit", "test")
    second = replace(first, payload_bytes=1000, seconds=0.003)
    holdout = replace(first, payload_bytes=500, seconds=0.010, split="holdout")
    bandwidth, latency = fit_network_profiles([first, second, holdout])["network"]
    assert bandwidth == pytest.approx(8_000_000)
    assert latency == pytest.approx(0.002)
    with pytest.raises(ValueError, match="both fit and holdout"):
        fit_network_profiles([first, second, replace(first, split="holdout")])


def test_bundled_held_out_observations():
    errors = validate_profiles(CALIBRATION / "gpu_profiles.csv", CALIBRATION / "network_profiles.csv")
    assert sum(row.kind == "gpu" for row in errors) == 51
    assert sum(row.kind == "network" for row in errors) == 10
    assert all(not row.extrapolated for row in errors)
    known = next(row for row in errors if row.kind == "network" and row.coordinate == "bytes=1024")
    assert known.measured_seconds == pytest.approx(32.69e-6)
    assert known.absolute_error_seconds == pytest.approx(
        abs(known.measured_seconds - known.predicted_seconds)
    )
    assert known.absolute_relative_error_percent == pytest.approx(
        100 * known.absolute_error_seconds / known.measured_seconds
    )


def test_calibrated_scenario_uses_published_token_axis_and_simulates():
    path = CALIBRATION / "calibrated_llama2_70b.json"
    topology = load_calibrated_topology(path)
    model, workload = load_workload(path)
    gpu = topology.gpus[0]
    assert isinstance(gpu.prefill_profile, TokenComputeProfile)
    assert gpu.prefill_profile.estimate(2, 250, 3).seconds == pytest.approx(0.012)
    assert gpu.decode_profile.estimate(4, 128, 2) == gpu.decode_profile.estimate(4, 512, 2)
    assert gpu.decode_profile.estimate(1, 128, 2).extrapolated
    allocation = Allocation(tuple(gpu.id for gpu in topology.gpus), (12,) * 6 + (4, 4))
    result = simulate_pipeline(allocation, topology, model, workload)
    assert result.output_tokens_per_second == pytest.approx(39.3067741)
