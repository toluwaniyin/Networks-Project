"""Map when including an optional GPU improves simulated throughput."""

from pathlib import Path

from ._optional_gpu import optional_gpu_comparison
from ._reporting import output_argument, pyplot, save
from ._scenarios import optional_gpu_topology

BANDWIDTH_GBPS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)
RELATIVE_SPEED = (0.25, 0.4, 0.6, 0.8, 1, 1.25, 1.6, 2, 3, 4)


def run(output_dir: Path) -> None:
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm

    rows = [
        {
            "bandwidth_gbps": bandwidth,
            "relative_speed": speed,
            **optional_gpu_comparison(optional_gpu_topology(bandwidth_gbps=bandwidth, relative_speed=speed)),
        }
        for speed in RELATIVE_SPEED for bandwidth in BANDWIDTH_GBPS
    ]
    gains = np.array([row["include_relative_throughput_percent"] for row in rows])
    gains = gains.reshape(len(RELATIVE_SPEED), len(BANDWIDTH_GBPS))
    limit = max(abs(gains.min()), abs(gains.max()), 1.0)
    plt = pyplot()
    fig, axis = plt.subplots(figsize=(6.5, 4.6), layout="constrained")
    # Compute cell edges in log space so each sample is centered on its bin.
    def edges(values):
        log = np.log(values)
        return np.exp(np.r_[log[0] - (log[1] - log[0]) / 2,
                            (log[1:] + log[:-1]) / 2,
                            log[-1] + (log[-1] - log[-2]) / 2])

    heat = axis.pcolormesh(edges(BANDWIDTH_GBPS), edges(RELATIVE_SPEED), gains,
                          cmap="PuOr", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    if gains.min() < 0 < gains.max():
        contour = axis.contour(BANDWIDTH_GBPS, RELATIVE_SPEED, gains, levels=[0],
                               colors="#202328", linewidths=1.3)
        axis.clabel(contour, fmt={0: "Equal throughput"}, inline=True, fontsize=8)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks((0.05, 0.25, 1, 4, 16, 32), ("0.05", "0.25", "1", "4", "16", "32"))
    axis.set_yticks((0.25, 0.5, 1, 2, 4), ("0.25", "0.5", "1", "2", "4"))
    axis.grid(False)
    axis.set_xlabel("Optional GPU bandwidth (Gbit/s)")
    axis.set_ylabel("Optional GPU speed relative to GPU A (×)")
    fig.colorbar(heat, ax=axis, label="Throughput change when GPU C is required (%)")
    save(output_dir, "phase_diagram", rows, fig)


if __name__ == "__main__":
    run(output_argument(__doc__))
