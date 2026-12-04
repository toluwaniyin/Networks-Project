"""Sweep the bandwidth of links incident to an optional GPU."""

from pathlib import Path

from ._optional_gpu import run_sweep
from ._reporting import output_argument


def run(output_dir: Path) -> None:
    run_sweep(output_dir, "bandwidth_sweep", "bandwidth_gbps",
              (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32), "Optional GPU bandwidth (Gbit/s)")


if __name__ == "__main__":
    run(output_argument(__doc__))
