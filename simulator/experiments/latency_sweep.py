"""Sweep the one-way propagation latency of links incident to an optional GPU."""

from pathlib import Path

from ._optional_gpu import run_sweep
from ._reporting import output_argument


def run(output_dir: Path) -> None:
    run_sweep(output_dir, "latency_sweep", "latency_us",
              (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000), "Optional GPU one-way latency (µs)")


if __name__ == "__main__":
    run(output_argument(__doc__))
