"""Compare optimized pipelines and replicas across model sizes and GPU pools."""

from dataclasses import replace
from itertools import permutations
from pathlib import Path

from ..config import NetworkLink, Topology
from ..costs import gpu_memory_bytes
from ..optimization._placement import layer_capacities
from ..optimization.baselines import replicas_baseline
from ..optimization.exhaustive import exhaustive_search
from ._reporting import EXCLUDE, INCLUDE, metrics, output_argument, pyplot, save
from ._scenarios import MODEL, WORKLOAD, synthetic_gpu

MEMORY_GB = (0.65, 1.2)
BANDWIDTH_GBPS = (0, 1, 20)
MODEL_DEPTHS = (2, 3, 4, 6, 8, 10)


def _topology(memory_gb: float, bandwidth_gbps: float) -> Topology:
    gpus = tuple(
        synthetic_gpu(gpu_id, speed, round(memory_gb * 1e9))
        for gpu_id, speed in (("gpu-a", 1.0), ("gpu-b", 0.8), ("gpu-c", 1.4))
    )
    links = tuple(
        NetworkLink(source.id, destination.id, bandwidth_gbps * 1e9, 100e-6)
        for source, destination in permutations(gpus, 2)
    ) if bandwidth_gbps else ()
    return Topology(gpus, links)


def run(output_dir: Path) -> None:
    plt = pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.7), sharex=True, sharey=True, layout="constrained")
    rows = []
    for row, memory in enumerate(MEMORY_GB):
        for column, bandwidth in enumerate(BANDWIDTH_GBPS):
            topology = _topology(memory, bandwidth)
            axis = axes[row, column]
            cases = []
            for layers in MODEL_DEPTHS:
                parameters = round(MODEL.total_parameters * layers / MODEL.num_layers)
                model = replace(MODEL, num_layers=layers, total_parameters=parameters)
                pipeline = exhaustive_search(topology, model, WORKLOAD).best_throughput
                replicas = replicas_baseline(topology, model, WORKLOAD)
                layer_capacity = layer_capacities(topology, model, WORKLOAD)[topology.gpus[0].id]
                replica_bytes = gpu_memory_bytes(topology.gpus[0], model,
                                                 replace(WORKLOAD, concurrent_microbatches=1), layers)
                cases.append({
                    "model_parameters_millions": parameters / 1e6,
                    "model_layers": layers,
                    "memory_per_gpu_gb": memory,
                    "link_bandwidth_gbps": bandwidth,
                    "directed_link_count": len(topology.links),
                    "pipeline_layer_capacity_per_gpu": layer_capacity,
                    "replica_required_bytes_per_gpu": replica_bytes,
                    "seed": WORKLOAD.random_seed,
                    **metrics(pipeline, "pipeline"),
                    **metrics(replicas, "replicas"),
                })
            rows.extend(cases)
            sizes = [case["model_parameters_millions"] for case in cases]
            for prefix, label, color, marker in (
                ("pipeline", "Best pipeline", INCLUDE, "o"),
                ("replicas", "Replicas", EXCLUDE, "s"),
            ):
                values = [case[f"{prefix}_output_tokens_per_second"] for case in cases]
                axis.plot(sizes, values, color=color, label=label, marker=marker, markersize=4)
                offset = -7 if prefix == "pipeline" else 7
                missing = [size + offset for size, value in zip(sizes, values) if value is None]
                axis.scatter(missing, [0] * len(missing), color=color, marker="x", s=20, clip_on=False)
            network = f"{bandwidth:g} Gbit/s" if bandwidth else "Disconnected"
            axis.set_title(f"{memory:g} GB/GPU · {network}")
            axis.set_ylim(bottom=0)
            if column == 0:
                axis.set_ylabel("Throughput (output tokens/s)")
            if row == len(MEMORY_GB) - 1:
                axis.set_xlabel("Model parameters (millions)")
    axes[0, 0].legend()
    fig.supxlabel("× at zero indicates infeasibility", fontsize=9)
    save(output_dir, "replicas", rows, fig)


if __name__ == "__main__":
    run(output_argument(__doc__))
