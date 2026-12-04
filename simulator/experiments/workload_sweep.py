"""Vary prompt length, generation length, microbatch size, and concurrency."""

from dataclasses import replace
from pathlib import Path

from ..optimization.baselines import replicas_baseline
from ..optimization.exhaustive import exhaustive_search
from ._reporting import EXCLUDE, INCLUDE, metrics, output_argument, pyplot, save
from ._scenarios import MODEL, WORKLOAD, optional_gpu_topology

FACTORS = (
    ("prompt_length", (64, 128, 256, 512, 1024, 1536), "Prompt length (tokens)"),
    ("generation_length", (4, 8, 16, 32, 64, 96), "Generation length (tokens)"),
    ("microbatch_size", (1, 2, 4, 8), "Microbatch size (requests)"),
    ("concurrent_microbatches", (1, 2, 3, 4, 6, 8), "Concurrent microbatches"),
)


def run(output_dir: Path) -> None:
    topology = optional_gpu_topology()
    regimes = (
        ("prefill_heavy", replace(WORKLOAD, prompt_length=1024, generation_length=4), INCLUDE, "o"),
        ("decode_heavy", replace(WORKLOAD, prompt_length=128, generation_length=64), EXCLUDE, "s"),
    )
    plt = pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), layout="constrained")
    rows = []
    for axis, (factor, values, xlabel) in zip(axes.flat, FACTORS, strict=True):
        for name, reference, color, marker in regimes:
            throughput = []
            for value in values:
                workload = replace(reference, **{factor: value})
                exact = exhaustive_search(topology, MODEL, workload)
                pipeline = exact.best_throughput
                if not exact.completed or pipeline is None:
                    raise RuntimeError("Workload sweep requires a feasible exact pipeline")
                replicas = replicas_baseline(topology, MODEL, workload)
                throughput.append(pipeline.output_tokens_per_second)
                rows.append({
                    "regime": name,
                    "factor": factor,
                    "factor_value": value,
                    "prompt_length": workload.prompt_length,
                    "generation_length": workload.generation_length,
                    "microbatch_size": workload.microbatch_size,
                    "concurrent_microbatches": workload.concurrent_microbatches,
                    "total_requests": workload.total_requests,
                    "seed": workload.random_seed,
                    **metrics(pipeline, "pipeline"),
                    **metrics(replicas, "replicas"),
                })
            axis.plot(values, throughput, color=color, marker=marker, markersize=4,
                      label=name.replace("_", " ").capitalize() + " reference")
        axis.set_xlabel(xlabel)
        if factor != "concurrent_microbatches":
            axis.set_xscale("log", base=2)
        axis.set_xticks(values, [str(value) for value in values])
        axis.set_ylabel("Pipeline throughput (output tokens/s)")
    axes[0, 0].legend()
    save(output_dir, "workload_sweep", rows, fig)


if __name__ == "__main__":
    run(output_argument(__doc__))
