"""Exact comparisons for optional-GPU experiments."""

from functools import cache
from pathlib import Path
from typing import Callable

from ..config import Topology
from ..optimization.exhaustive import exhaustive_search
from ._reporting import EXCLUDE, INCLUDE, metrics, pyplot, save
from ._scenarios import MODEL, OPTIONAL_GPU, SEED, WORKLOAD, optional_gpu_topology, without_optional


@cache
def _best_excluding(topology: Topology):
    return exhaustive_search(topology, MODEL, WORKLOAD).best_throughput


def optional_gpu_comparison(topology: Topology) -> dict:
    include = exhaustive_search(topology, MODEL, WORKLOAD, required_gpu_ids=(OPTIONAL_GPU,))
    exclude = _best_excluding(without_optional(topology))
    if not include.completed or include.best_throughput is None or exclude is None:
        raise RuntimeError("The optional-GPU comparison requires two feasible, completed search spaces")
    included = include.best_throughput
    delta = 100 * (included.output_tokens_per_second / exclude.output_tokens_per_second - 1)
    return {
        "seed": SEED,
        **metrics(included, "include"),
        **metrics(exclude, "exclude"),
        "include_relative_throughput_percent": delta,
        "beneficial_to_include": delta > 0,
        "unrestricted_output_tokens_per_second": max(
            included.output_tokens_per_second, exclude.output_tokens_per_second
        ),
    }


def run_sweep(
    output_dir: Path, name: str, factor: str, values: tuple[float, ...], xlabel: str,
    *, extra_metrics: Callable[[float, dict], dict] | None = None,
) -> None:
    rows = [
        {factor: value, **optional_gpu_comparison(optional_gpu_topology(**{factor: value}))}
        for value in values
    ]
    if extra_metrics is not None:
        for row in rows:
            row.update(extra_metrics(row[factor], row))
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    for prefix, label, color, marker in (
        ("include", "Best including GPU C", INCLUDE, "o"),
        ("exclude", "Best excluding GPU C", EXCLUDE, "s"),
    ):
        axes[0].plot(values, [row[f"{prefix}_output_tokens_per_second"] for row in rows],
                     label=label, color=color, marker=marker, markersize=4)
        axes[1].plot(values, [1000 * row[f"{prefix}_p95_seconds"] for row in rows],
                     color=color, marker=marker, markersize=4)
    axes[0].set_ylabel("Throughput (output tokens/s)")
    axes[1].set_ylabel("P95 request latency (ms)")
    axes[0].legend(loc="best")
    ticks = (*values[::2], values[-1]) if len(values) % 2 == 0 else values[::2]
    for axis in axes:
        axis.set_xlabel(xlabel)
        axis.set_xscale("log")
        axis.set_xticks(ticks, [f"{value:g}" for value in ticks])
    save(output_dir, name, rows, fig)
