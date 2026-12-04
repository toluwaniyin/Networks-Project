"""Sweep the compute speed of an optional GPU at a fixed network setting."""

from pathlib import Path

from ._optional_gpu import run_sweep
from ._reporting import output_argument


def run(output_dir: Path) -> None:
    run_sweep(output_dir, "compute_sweep", "relative_speed",
              (0.25, 0.4, 0.6, 0.8, 1, 1.25, 1.6, 2, 3, 4), "Optional GPU speed relative to GPU A (×)")


if __name__ == "__main__":
    run(output_argument(__doc__))
