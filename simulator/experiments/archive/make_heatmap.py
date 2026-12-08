"""Render the compact paper heatmap from the committed core sweep."""

import argparse
import json
from pathlib import Path

import numpy as np

from .._reporting import pyplot
from ..baseline import SELECTION_LEVELS
from ..scenarios import ROOT, WORKLOADS
from .plot import TITLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "plots" / "baseline")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = map(json.loads, (ROOT / "results/core_results.jsonl").read_text().splitlines())
    rows = {
        (row["cluster"], row["workload"], row["policy"], row["congestion"]): row
        for record in records if "/selection/" in record["key"]
        for row in record["rows"] if row["policy"] in ("heuristic", "dp")
    }
    maximum = max(n for row in rows.values() for n in row.get("layers", ()))
    plt = pyplot()
    fig, axes = plt.subplots(4, 2, figsize=(7, 6), sharex=True, layout="constrained")
    cases = [(cluster, workload) for cluster in ("homogeneous", "heterogeneous")
             for workload in WORKLOADS]
    for (cluster, workload), (left, right) in zip(cases, axes, strict=True):
        for ax, policy in ((left, "heuristic"), (right, "dp")):
            runs = [rows[cluster, workload, policy, load] for load in SELECTION_LEVELS]
            devices = runs[0]["available_gpus"]
            matrix = np.full((len(devices), len(runs)), np.nan)
            for col, run in enumerate(runs):
                if "gpus" in run:
                    layers = dict(zip(run["gpus"], run["layers"], strict=True))
                    matrix[:, col] = [layers.get(device["id"], 0) for device in devices]
            image = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=maximum)
            for (row, col), value in np.ndenumerate(matrix):
                ax.text(col, row, "—" if np.isnan(value) else f"{value:.0f}", ha="center",
                        va="center", fontsize=6, color="white" if value > .55 * maximum else "#203040")
            ax.set_yticks(range(len(devices)), labels=[
                f"{d['id']} {d['type']} R{d['rack']}" for d in devices
            ] if ax is left else [""] * len(devices))
            ax.tick_params(axis="y", length=0, labelsize=6)
            ax.grid(False)
            for index, (a, b) in enumerate(zip(devices, devices[1:])):
                if a["rack"] != b["rack"]:
                    ax.axhline(index + .5, color="#8495A7", lw=.8)
        left.set_ylabel(f"{cluster.title()}\n{TITLES[workload]}", fontsize=8)
    for ax, title in zip(axes[0], ("Heuristic", "DP"), strict=True):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xticks(range(len(SELECTION_LEVELS)),
                      labels=[f"{100 * load:g}" for load in SELECTION_LEVELS],
                      rotation=45, ha="right", fontsize=7)
    fig.supxlabel("Rack 0 uplink congestion (%)", fontsize=9)
    fig.colorbar(image, ax=axes, label="Assigned Transformer blocks", shrink=.8)
    fig.savefig(args.output / "core_selection_heatmap_paper.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
