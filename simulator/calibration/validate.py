"""CPU-only validation against held-out GPU observations and transfer timings."""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import mean

from ..config import NetworkLink
from ..profiles import TokenComputeProfile
from .data import (
    build_gpu_profiles,
    fit_network_profiles,
    read_gpu_observations,
    read_network_observations,
)

DATA_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PredictionError:
    kind: str
    profile: str
    coordinate: str
    measured_seconds: float
    predicted_seconds: float
    absolute_error_seconds: float
    absolute_relative_error_percent: float
    extrapolated: bool
    source: str


def validate_profiles(
    gpu_path: str | Path, network_path: str | Path
) -> list[PredictionError]:
    gpu_rows = read_gpu_observations(gpu_path)
    network_rows = read_network_observations(network_path)
    compute = build_gpu_profiles(gpu_rows)
    links = {
        name: NetworkLink("source", "destination", *parameters)
        for name, parameters in fit_network_profiles(network_rows).items()
    }
    fit_sizes: dict[str, list[int]] = {profile: [] for profile in links}
    for row in network_rows:
        if row.split == "fit":
            fit_sizes[row.profile_id].append(row.payload_bytes)
    errors = []
    for row in gpu_rows:
        if row.split == "holdout":
            profile = compute[row.key]
            if isinstance(profile, TokenComputeProfile):
                assert row.aggregate_tokens is not None
                prediction = profile.estimate_tokens(row.aggregate_tokens, row.layer_count)
                coordinate = f"aggregate_tokens={row.aggregate_tokens}"
            else:
                assert row.batch_size is not None and row.context_length is not None
                prediction = profile.estimate(row.batch_size, row.context_length, row.layer_count)
                coordinate = f"batch={row.batch_size}, context={row.context_length}"
            error = abs(prediction.seconds - row.seconds)
            errors.append(PredictionError(
                "gpu", " / ".join(row.key), f"{coordinate}, layers={row.layer_count}",
                row.seconds, prediction.seconds, error, 100 * error / row.seconds,
                prediction.extrapolated, row.source,
            ))
    for row in network_rows:
        if row.split == "holdout":
            predicted = links[row.profile_id].transfer_seconds(row.payload_bytes)
            error = abs(predicted - row.seconds)
            sizes = fit_sizes[row.profile_id]
            errors.append(PredictionError(
                "network", row.profile_id, f"bytes={row.payload_bytes}", row.seconds,
                predicted, error, 100 * error / row.seconds,
                not min(sizes) <= row.payload_bytes <= max(sizes), row.source,
            ))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, default=DATA_DIR / "gpu_profiles.csv")
    parser.add_argument("--network", type=Path, default=DATA_DIR / "network_profiles.csv")
    parser.add_argument("--output", type=Path, help="Write held-out errors to this CSV path")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {args.gpu.resolve(), args.network.resolve()}:
        parser.error("Output CSV must differ from both measurement inputs")

    errors = validate_profiles(args.gpu, args.network)
    for kind, profile in sorted({(row.kind, row.profile) for row in errors}):
        group = [row for row in errors if (row.kind, row.profile) == (kind, profile)]
        mae = mean(row.absolute_error_seconds for row in group)
        mape = mean(row.absolute_relative_error_percent for row in group)
        print(f"{kind} {profile}: {len(group)} holdout, MAE {mae:.6g} s, MAPE {mape:.2f}%")
    for kind in ("gpu", "network"):
        if all(row.kind != kind for row in errors):
            print(f"{kind}: no held-out observations")
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(PredictionError)],
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(row) for row in errors)


if __name__ == "__main__":
    main()
