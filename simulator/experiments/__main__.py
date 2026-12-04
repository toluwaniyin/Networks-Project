"""Run all reproducible Phase 6 experiments."""

from . import bandwidth_sweep, compute_sweep, latency_sweep, optimality_gap, phase_diagram, replicas, strategy_comparison, workload_sweep
from ._reporting import output_argument


def main() -> None:
    output_dir = output_argument(__doc__)
    for experiment in (
        bandwidth_sweep, latency_sweep, compute_sweep, workload_sweep,
        optimality_gap, replicas, phase_diagram, strategy_comparison,
    ):
        experiment.run(output_dir)


if __name__ == "__main__":
    main()
