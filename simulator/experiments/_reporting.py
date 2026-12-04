"""Shared CSV, plot, and command-line conventions for experiments."""

import argparse
import csv
from pathlib import Path

from ..config import Allocation
from ..pipeline import PipelineResult, ReplicaResult

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1]
INCLUDE = "#007C83"
EXCLUDE = "#80529B"


def metrics(result: PipelineResult | ReplicaResult | None, prefix: str) -> dict:
    placement = result.allocation if result else None
    gpu_ids = placement.gpu_ids if isinstance(placement, Allocation) else placement
    layers = placement.layer_counts if isinstance(placement, Allocation) else None
    return {
        f"{prefix}_feasible": result is not None,
        f"{prefix}_gpu_ids": "|".join(gpu_ids) if gpu_ids else "",
        f"{prefix}_layer_counts": "|".join(map(str, layers)) if layers else "",
        f"{prefix}_output_tokens_per_second": result.output_tokens_per_second if result else None,
        f"{prefix}_requests_per_second": result.requests_per_second if result else None,
        f"{prefix}_makespan_seconds": result.makespan_seconds if result else None,
        f"{prefix}_mean_latency_seconds": result.mean_request_latency_seconds if result else None,
        f"{prefix}_p95_seconds": result.p95_request_latency_seconds if result else None,
        f"{prefix}_mean_ttft_seconds": result.mean_time_to_first_token_seconds if result else None,
        f"{prefix}_mean_tpot_seconds": result.mean_time_per_output_token_seconds if result else None,
        f"{prefix}_max_gpu_utilization": max(result.gpu_utilization.values()) if result else None,
        f"{prefix}_max_link_utilization": max(result.link_utilization.values(), default=0) if result else None,
        f"{prefix}_used_extrapolated_compute": result.used_extrapolated_compute if result else None,
    }


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDE2E7",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return plt


def save(output_dir: Path, name: str, rows: list[dict], figure) -> None:
    results = output_dir / "results"
    plots = output_dir / "plots"
    results.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    with (results / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    figure.savefig(plots / f"{name}.pdf")
    figure.savefig(plots / f"{name}.png", dpi=300)
    pyplot().close(figure)
    print(f"{name}: {len(rows)} scenarios")


def output_argument(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Parent directory for results/ and plots/")
    return parser.parse_args().output_dir
