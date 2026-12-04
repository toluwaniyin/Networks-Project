"""Compare every placement strategy on matched synthetic scenarios."""

from dataclasses import replace
from pathlib import Path

from ..optimization.baselines import (
    all_gpus_baseline,
    compute_only_baseline,
    network_only_baseline,
    replicas_baseline,
)
from ..optimization.exhaustive import exhaustive_search
from ..optimization.heuristic import topology_aware_search
from ._reporting import EXCLUDE, INCLUDE, metrics, output_argument, pyplot, save
from ._scenarios import MODEL, WORKLOAD, optional_gpu_topology


def run(output_dir: Path) -> None:
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25), sharex=True, sharey=True,
                             layout="constrained")
    rows = []
    for axis, (scenario, bandwidth, parameters) in zip(axes, (
        ("Slow GPU C links", 1, 500_000_000),
        ("Fast GPU C links", 4, 500_000_000),
        ("Replicas fit on all GPUs", 4, 260_000_000),
    ), strict=True):
        topology = optional_gpu_topology(bandwidth_gbps=bandwidth)
        model = replace(MODEL, total_parameters=parameters)
        args = topology, model, WORKLOAD
        exact = exhaustive_search(*args)
        if not exact.completed:
            raise RuntimeError("The strategy comparison requires a complete exact search")
        outcomes = (
            ("All GPUs", all_gpus_baseline(*args)),
            ("Compute only", compute_only_baseline(*args)),
            ("Network only", network_only_baseline(*args)),
            ("Replicas", replicas_baseline(*args)),
            ("Heuristic", topology_aware_search(*args, search_budget=30).best),
            ("Exhaustive pipeline", exact.best_throughput),
        )
        axis.set_title(scenario)
        for index, (strategy, result) in enumerate(outcomes):
            rows.append({
                "scenario": scenario,
                "strategy": strategy,
                "optional_bandwidth_gbps": bandwidth,
                "parameters": parameters,
                "seed": WORKLOAD.random_seed,
                **metrics(result, "result"),
            })
            if result is None:
                axis.text(0.02, index, "Infeasible", transform=axis.get_yaxis_transform(),
                          va="center", fontsize=8)
            else:
                color = INCLUDE if index >= 4 else EXCLUDE if index == 3 else "#6B7884"
                axis.barh(index, result.output_tokens_per_second, color=color)
        axis.set_yticks(range(len(outcomes)), [name for name, _ in outcomes])
    axes[0].invert_yaxis()
    fig.supxlabel("Throughput (output tokens/s)")
    save(output_dir, "strategy_comparison", rows, fig)


if __name__ == "__main__":
    run(output_argument(__doc__))
