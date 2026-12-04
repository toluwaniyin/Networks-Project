"""Compare the heuristic with completed exact searches on seeded small topologies."""

from dataclasses import replace
from itertools import permutations
from pathlib import Path
from random import Random

from ..config import NetworkLink, Topology
from ..optimization.exhaustive import exhaustive_search
from ..optimization.heuristic import optimality_gap_percent, topology_aware_search
from ._reporting import EXCLUDE, INCLUDE, metrics, output_argument, pyplot, save
from ._scenarios import MODEL, SEED, WORKLOAD, synthetic_gpu

HEURISTIC_BUDGET = 30
TIGHT_BUDGET = 6


def _random_topology(seed: int) -> Topology:
    rng = Random(seed)
    gpu_count = 3 + ((seed - SEED) % 2)
    gpus = tuple(
        synthetic_gpu(f"gpu-{index + 1}", rng.uniform(0.45, 2.5),
                      rng.choice((650_000_000, 850_000_000, 1_150_000_000)))
        for index in range(gpu_count)
    )
    links = tuple(
        NetworkLink(source.id, destination.id, rng.uniform(0.20, 12) * 1e9,
                    rng.uniform(25, 900) * 1e-6)
        for (source_index, source), (destination_index, destination) in permutations(enumerate(gpus), 2)
        if rng.random() >= 0.2 or destination_index == source_index + 1
    )
    return Topology(gpus, links)


def run(output_dir: Path) -> None:
    model = replace(MODEL, num_layers=5)
    rows = []
    for seed in range(SEED, SEED + 12):
        topology = _random_topology(seed)
        workload = replace(WORKLOAD, total_requests=12, generation_length=8, random_seed=seed)
        heuristic = topology_aware_search(topology, model, workload, search_budget=HEURISTIC_BUDGET)
        tight = topology_aware_search(topology, model, workload, search_budget=TIGHT_BUDGET)
        exact = exhaustive_search(topology, model, workload)
        gap = optimality_gap_percent(heuristic, exact)
        tight_gap = optimality_gap_percent(tight, exact)
        if not exact.completed or exact.best_throughput is None:
            raise RuntimeError(f"Seed {seed} requires a feasible completed exact search")
        if any(value is not None and value < 0 for value in (gap, tight_gap)):
            raise RuntimeError(f"Seed {seed} produced a heuristic throughput above exact")
        rows.append({
            "seed": seed,
            "gpu_count": len(topology.gpus),
            "directed_link_count": len(topology.links),
            "model_layers": model.num_layers,
            "heuristic_budget": HEURISTIC_BUDGET,
            "tight_heuristic_budget": TIGHT_BUDGET,
            **metrics(heuristic.best, "heuristic"),
            **metrics(exact.best_throughput, "exact"),
            "optimality_gap_percent": gap,
            "tight_heuristic_optimality_gap_percent": tight_gap,
            "tight_heuristic_throughput": tight.best.output_tokens_per_second if tight.best else None,
            "heuristic_runtime_seconds": heuristic.runtime_seconds,
            "exact_runtime_seconds": exact.runtime_seconds,
            "exact_completed": exact.completed,
            "heuristic_simulations": heuristic.simulations,
            "exact_candidates": exact.candidates_checked,
            "exact_simulations": exact.feasible_evaluated,
            "heuristic_stop_reason": heuristic.stop_reason,
        })

    plt = pyplot()
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.8), sharex=True, layout="constrained")
    indices = list(range(len(rows)))
    valid = [(index, row["optimality_gap_percent"]) for index, row in enumerate(rows)
             if row["optimality_gap_percent"] is not None]
    tight_valid = [(index, row["tight_heuristic_optimality_gap_percent"]) for index, row in enumerate(rows)
                   if row["tight_heuristic_optimality_gap_percent"] is not None]
    axes[0].bar([index for index, _ in tight_valid], [gap for _, gap in tight_valid],
                color=EXCLUDE, width=0.55, label=f"Budget {TIGHT_BUDGET}")
    axes[0].scatter([index for index, _ in valid], [gap for _, gap in valid], color=INCLUDE,
                    s=22, clip_on=False, zorder=4, label=f"Budget {HEURISTIC_BUDGET}")
    for index, row in enumerate(rows):
        if row["optimality_gap_percent"] is None:
            axes[0].text(index, 0, "No seed", rotation=90, ha="center", va="bottom")
    largest_gap = max((gap for _, gap in valid + tight_valid), default=0)
    axes[0].set_ylim(0, max(1, largest_gap * 1.18))
    axes[0].set_ylabel("Throughput gap (%)")
    axes[0].legend(loc="upper left")
    for key, label, color, marker in (("heuristic", "Heuristic", INCLUDE, "o"),
                                      ("exact", "Exhaustive", EXCLUDE, "s")):
        axes[1].plot(indices, [1000 * row[f"{key}_runtime_seconds"] for row in rows],
                     label=label, color=color, marker=marker, markersize=4)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Optimization time (ms)")
    axes[1].set_xlabel("Topology seed")
    axes[1].set_xticks(indices, [row["seed"] for row in rows])
    axes[1].legend()
    save(output_dir, "optimality_gap", rows, fig)


if __name__ == "__main__":
    run(output_argument(__doc__))
