"""Render the six figures for the final measurement-based paper."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from ._reporting import figure_topology, pyplot
from .scenarios import ROOT

WORKLOADS = {"summarization": "CNN/DailyMail", "decode": "Azure decode-heavy"}
ALGORITHMS = {"heuristic": "Original heuristic", "dp": "Original DP",
              "physical": "Physical-link heuristic", "exhaustive": "Exhaustive physical",
              "hybrid": "Original hybrid", "drain-aware": "Drain-aware hybrid"}
COLORS = {"heuristic": "#176C80", "dp": "#A05045", "physical": "#5B4996",
          "exhaustive": "#586B40", "hybrid": "#986127", "drain-aware": "#5B4996"}


def plain_log_axis(axis, subs=(1,)):
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def read(results, section):
    with (results / f"validity_{section}.jsonl").open() as file:
        return [row for row in map(json.loads, file) if row.get("experiment") != "metadata"]


def figure_profiles(plt, rows):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.1), layout="constrained")
    panels = [("dense", "context", "Dense operators · token count"),
              ("prefill", "context", "Prefill attention · prompt length"),
              ("decode", "context", "Decode attention · context length"),
              ("decode", "batch", "Decode attention · batch size")]
    for ax, (operator, axis, title) in zip(axes.flat, panels, strict=True):
        selected = [r for r in rows if r["operator"] == operator and r["axis"] == axis]
        values = [r["measured_s"] * 1e3 for r in selected]
        ax.plot([min(values), max(values)], [min(values), max(values)], color="#87929C", lw=1)
        for device, color in (("A100", COLORS["heuristic"]), ("H100", COLORS["dp"])):
            points = [r for r in selected if r["device"] == device]
            ax.scatter([r["measured_s"] * 1e3 for r in points],
                       [r["predicted_s"] * 1e3 for r in points],
                       s=13, alpha=.55, color=color, label=device)
        ax.set(xscale="log", yscale="log", title=title,
               xlabel="Measured time (ms)", ylabel="Predicted time (ms)")
        plain_log_axis(ax.xaxis, (1, 3))
        plain_log_axis(ax.yaxis, (1, 3))
    axes[0, 0].legend()
    return fig


def figure_network(plt, rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for i, (workload, title) in enumerate(WORKLOADS.items()):
        for j, kind in enumerate(("controlled", "selection")):
            ax = axes[i, j]
            algorithms = ("local", "remote") if j == 0 else ("heuristic", "dp", "physical")
            for batch, style in [(1, "--"), (4, "-")]:
                for algorithm in algorithms:
                    series = sorted((r for r in rows if r.get("kind") == kind and r["workload"] == workload
                                     and r["timing"] == "vidur" and r["mixed"] and r["uplink_gbps"] == 100
                                     and r["algorithm"] == algorithm and r["batch"] == batch),
                                    key=lambda r: r["residual_gbps"])
                    label = {"local": "Local A100", "remote": "Remote H100"}.get(
                        algorithm, ALGORITHMS.get(algorithm))
                    color = {"local": COLORS["heuristic"], "remote": COLORS["dp"]}.get(
                        algorithm, COLORS.get(algorithm))
                    ax.plot([r["residual_gbps"] for r in series], [r["tps"] for r in series],
                            style, marker=".", color=color, label=f"{label}, B={batch}")
            if kind == "selection":
                marked = [r for r in series if not r["includes_rack0"]]
                ax.scatter([r["residual_gbps"] for r in marked], [r["tps"] for r in marked],
                           facecolors="none", edgecolors=COLORS["physical"], s=70, zorder=4,
                           label="Rack 0 not used (physical, B=4)")
            ax.set(xscale="log", title=f"{title} · {'GPU pair' if j == 0 else 'eight GPUs'}",
                   xlabel="Free bandwidth on congested uplink (Gbit/s)", ylabel="Tokens/s")
            plain_log_axis(ax.xaxis)
            if (i, j) == (0, 0):
                ax.legend(fontsize=7, handlelength=3.5, loc="upper left")
            elif (i, j) == (1, 1):
                ax.legend(fontsize=7, handlelength=3.5, loc="upper right")
    return fig


def figure_physical(plt, optimum, robust):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    groups = [*product(WORKLOADS, (0, .99, .9995)), ("synthetic", None)]
    x = np.arange(len(groups))
    for i, algorithm in enumerate(("heuristic", "dp", "physical", "exhaustive")):
        ratios = []
        for workload, load in groups:
            group = {r["algorithm"]: r for r in optimum
                     if r.get("workload", "synthetic") == workload and r.get("congestion") == load}
            ratios.append(group[algorithm]["physical_objective_s"] /
                          group["exhaustive"]["physical_objective_s"])
        left.bar(x + (i - 1.5) * .19, ratios, width=.18, color=COLORS[algorithm],
                 label=ALGORITHMS[algorithm])
    labels = [f"{'CNN' if w == 'summarization' else 'Azure'}\n{100 * load:g}%"
              if load is not None else "Shared-link\ntest" for w, load in groups]
    left.tick_params(axis="x", labelsize=8)
    left.set(xticks=x, xticklabels=labels, ylabel="Link-aware score / best possible",
             title="Small cases")
    left.legend(fontsize=7)
    keys = ("workload", "congestion", "layout_seed", "stream_seed")
    paired = {}
    for row in robust:
        paired.setdefault(tuple(row[k] for k in keys), {})[row["algorithm"]] = row
    for algorithm, offset in (("dp", -.09), ("physical", .09)):
        values = [100 * (r[algorithm]["tps"] / r["heuristic"]["tps"] - 1) for r in paired.values()]
        values.sort()
        right.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                   color=COLORS[algorithm], label=ALGORITHMS[algorithm])
        right.axvline(median(values), ymin=0, ymax=.12 + offset, color=COLORS[algorithm])
    right.axvline(0, color="#87929C", lw=.8)
    right.set(xlabel="Throughput change vs. original heuristic (%)",
              ylabel="Fraction of runs", title="Eight-GPU layouts")
    right.legend(fontsize=8)
    return fig


def figure_robust(plt, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    loads = sorted({r["congestion"] for r in rows})
    for ax, (workload, title) in zip(axes, WORKLOADS.items(), strict=True):
        for index, algorithm in enumerate(("heuristic", "dp", "physical")):
            data = [[r["tps"] for r in rows if r["workload"] == workload and r["congestion"] == load
                     and r["algorithm"] == algorithm] for load in loads]
            color = COLORS[algorithm]
            ax.boxplot(data, positions=np.arange(len(loads)) + (index - 1) * .23, widths=.19,
                       patch_artist=True, boxprops={"facecolor": color, "alpha": .55},
                       medianprops={"color": "black"}, flierprops={"markersize": 3}, manage_ticks=False)
            ax.plot([], [], color=color, label=ALGORITHMS[algorithm])
        ax.set(xticks=range(len(loads)), xticklabels=[f"{100 * load:g}%" for load in loads],
               xlabel="Background load on Rack 0 uplinks", ylabel="Tokens/s", title=title)
    axes[0].legend(fontsize=8)
    return fig


def figure_jobs(plt, rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 6.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, .9]})
    regular = [r for r in rows if not r["stress"]]
    policies = ("heuristic", "dp", "hybrid", "drain-aware")
    for i, (workload, title) in enumerate(WORKLOADS.items()):
        for j, size in enumerate((10, 256)):
            ax = axes[i, j]
            group = [r for r in regular if r["workload"] == workload and r["job_size"] == size]
            baseline = {r["pool"]: r["completion_s"] for r in group if r["algorithm"] == "heuristic"}
            for algorithm, style in zip(policies, ("--", "-s", "-^", ":o"), strict=True):
                series = [r for r in group if r["algorithm"] == algorithm and "completion_s" in r]
                ax.plot([r["pool"] for r in series],
                        [r["completion_s"] / baseline[r["pool"]] for r in series], style,
                        markersize=4, color=COLORS[algorithm], label=ALGORITHMS[algorithm])
            ax.set(title=f"{title} · {size} requests", xlabel="Available GPUs",
                   ylabel="Job time vs. heuristic", xticks=sorted(baseline))
        timing = ("baseline", "vidur")[i]
        stress = {r["algorithm"]: r for r in rows if r["stress"] and r["timing"] == timing}
        base = stress["heuristic"]["completion_s"]
        ax = axes[i, 2]
        ax.bar(range(4), [stress[p]["completion_s"] / base for p in policies],
               color=[COLORS[p] for p in policies])
        ax.axhline(1, color="#87929C", lw=.8)
        ax.set(title=f"50 Mbit/s link · {'Helix' if timing == 'baseline' else 'Vidur'} timings",
               ylabel="Job time vs. heuristic",
               xticks=range(4), xticklabels=["Heur.", "DP", "Hybrid", "Drain-aware"])
        ax.tick_params(axis="x", labelsize=7)
    axes[0, 0].legend(fontsize=7, handlelength=3.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "plots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    topology = figure_topology(plt)
    topology.savefig(args.output / "core_topology.pdf", dpi=300, bbox_inches="tight")
    plt.close(topology)
    robust = read(args.results, "robust")
    for name, figure in (
        ("profiles", figure_profiles(plt, read(args.results, "profiles"))),
        ("network", figure_network(plt, read(args.results, "network") + read(args.results, "network-tail"))),
        ("physical", figure_physical(plt, read(args.results, "optimum"), robust)),
        ("robustness", figure_robust(plt, robust)),
        ("jobs", figure_jobs(plt, read(args.results, "job"))),
    ):
        figure.savefig(args.output / f"validity_{name}.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()
