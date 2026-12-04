"""Sweep the one-way propagation latency of links incident to an optional GPU."""

from pathlib import Path

from ..config import Allocation
from ..pipeline import simulate_pipeline
from ._optional_gpu import run_sweep
from ._reporting import output_argument
from ._scenarios import MODEL, WORKLOAD, optional_gpu_topology


def run(output_dir: Path) -> None:
    def reversed_throughput(latency, row):
        ids = tuple(row["include_gpu_ids"].split("|"))
        layers = tuple(map(int, row["include_layer_counts"].split("|")))
        allocation = Allocation(ids[::-1], layers[::-1])
        topology = optional_gpu_topology(latency_us=latency)
        return {"reversed_include_output_tokens_per_second": simulate_pipeline(
            allocation, topology, MODEL, WORKLOAD
        ).output_tokens_per_second}

    run_sweep(output_dir, "latency_sweep", "latency_us",
              (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
              "Optional GPU one-way latency (µs)", extra_metrics=reversed_throughput)


if __name__ == "__main__":
    run(output_argument(__doc__))
