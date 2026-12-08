"""Render the selection results and the existing paper figures."""

import argparse
import json
from collections import defaultdict

import numpy as np

from ._reporting import pyplot
from .paper import LEVELS, ROOT, WORKLOADS

COLORS = dict(nearby="#466EB5", remote="#B5483D", heuristic="#007C83",
              dp="#80529B", hybrid="#D16935")
TITLES = dict(summarization="CNN/DailyMail", decode="Azure decode-heavy")


def curve(ax, rows, x, y, label, *, color=None, style="-o"):
    groups = defaultdict(list)
    for row in rows:
        if row.get(y) is not None:
            groups[row[x]].append(row[y])
    if not groups:
        return
    from statistics import median
    keys = sorted(groups)
    ax.plot(keys, [median(groups[k]) for k in keys], style, label=label, color=color, markersize=4)
    if any(len(g) > 1 for g in groups.values()):
        ax.fill_between(keys, [min(groups[k]) for k in keys], [max(groups[k]) for k in keys],
                        alpha=.12, color=color, linewidth=0)


def plot_selection(plt, rows, save):
    policies = {"heuristic": ("Heuristic", "#007C83", "-o"),
                "dp": ("DP", "#80529B", "--s"),
                "compute": ("Compute only", "#B5483D", ":^"),
                "network": ("Network only", "#466EB5", "-.D")}
    cases = [(cluster, workload) for cluster in ("homogeneous", "heterogeneous")
             for workload in WORKLOADS]
    levels = sorted({r["congestion"] for r in rows})
    ticks = [f"{100 * level:g}" for level in levels]
    maximum = max(n for row in rows for n in row.get("layers", ()))
    stress_boundary = len(LEVELS) - .5
    heat, heat_axes = plt.subplots(4, 4, figsize=(14, 10), layout="constrained", sharex=True)
    rates, rate_axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained", sharex=True)
    for i, (cluster, workload) in enumerate(cases):
        subset = [r for r in rows if r["cluster"] == cluster and r["workload"] == workload]
        devices = subset[0]["available_gpus"]
        title = f"{cluster.title()} · {TITLES[workload]}"
        rate_ax = rate_axes.flat[i]
        for j, (policy, (label, color, style)) in enumerate(policies.items()):
            runs = {r["congestion"]: r for r in subset if r["policy"] == policy}
            matrix = np.full((len(devices), len(levels)), np.nan)
            for col, level in enumerate(levels):
                run = runs[level]
                if "gpus" in run:
                    layers = dict(zip(run["gpus"], run["layers"], strict=True))
                    matrix[:, col] = [layers.get(device["id"], 0) for device in devices]
            ax = heat_axes[i, j]
            im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=maximum)
            for (row, col), value in np.ndenumerate(matrix):
                ax.text(col, row, "—" if np.isnan(value) else f"{value:.0f}", ha="center",
                        va="center", fontsize=7, color="white" if value > .55 * maximum else "#203040")
            ax.set_yticks(range(len(devices)), labels=[
                f"{d['id']} · {d['type']} · R{d['rack']}" for d in devices] if j == 0 else [])
            ax.tick_params(axis="y", length=0, labelsize=7)
            ax.grid(False)
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(title, fontsize=9)
            for line in (1.5, 4.5):
                ax.axhline(line, color="#A7B6C4", lw=.7)
            ax.axvline(stress_boundary, color="#8495A7", lw=1)

            rate_ax.plot(range(len(levels)), [runs[x].get("output_tps", np.nan) for x in levels],
                         style, label=label, color=color, markersize=3.5)
        rate_ax.set_title(title)
        rate_ax.set_ylabel("Output tokens/s")
        rate_ax.axvline(stress_boundary, color="#8495A7", lw=.8)
    for ax in (*heat_axes[-1], *rate_axes[-1]):
        ax.set_xticks(range(len(levels)), labels=ticks, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("Rack 0 uplink congestion (%)")
    heat.colorbar(im, ax=heat_axes, label="Assigned layers per GPU", shrink=.7)
    rate_axes[0, 0].legend(fontsize=8, ncol=2, loc="lower left")
    save(heat, "selection_heatmap")
    save(rates, "selection_throughput")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    rows = defaultdict(list)
    selection = []
    for line in (ROOT / "results/core_results.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "/selection/" in record["key"]:
            selection.extend(record["rows"])
        else:
            rows[int(record["key"][0])].extend(record["rows"])
    plt = pyplot()

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(ROOT / "plots" / f"core_{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    if selection:
        plot_selection(plt, selection, save)
    if args.selection_only:
        return

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.set(xlim=(-.2, 2.2), ylim=(-.2, 2.45))
    ax.axis("off")
    positions = {"Spine 0": (.6, 2), "Spine 1": (1.4, 2),
                 "ToR 0": (.45, 1.15), "ToR 1": (1.65, 1.15),
                 "Anchor H100": (.08, .25), "Nearby GPU": (.8, .25), "Remote H100": (1.91, .25)}
    active = {("Spine 1", "ToR 0"), ("Spine 1", "ToR 1"),
              ("ToR 0", "Anchor H100"), ("ToR 1", "Remote H100")}
    edges = [(s, t) for s in ("Spine 0", "Spine 1") for t in ("ToR 0", "ToR 1")]
    for a, b in edges + [("ToR 0", "Anchor H100"), ("ToR 0", "Nearby GPU"), ("ToR 1", "Remote H100")]:
        x, y = positions[a]
        u, v = positions[b]
        selected = (a, b) in active
        ax.plot([x, u], [y, v], color=COLORS["remote"] if selected else "#9AA9B7",
                linewidth=2 if selected else 1.3, zorder=0)
    for label, (x, y) in positions.items():
        ax.text(x, y, label, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.45", facecolor="#EDF3F7", edgecolor="#617687"))
    ax.text(1, -.1, "Two racks · eight GPUs per rack · three available", ha="center")
    save(fig, "topology")

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained", sharey=True)
    for ax, local in zip(axs, (0, .99), strict=True):
        for label in ("nearby", "remote"):
            subset = [dict(r, congestion=100 * r["remote_load"]) for r in rows[1]
                      if r["policy"] == label and r["local_load"] == local]
            curve(ax, subset, "congestion", "output_tps", label.title(), color=COLORS[label])
        ax.set(xlabel="Remote uplink utilization (%)", title=f"Local access at {local:.0%}")
    axs[0].set_ylabel("Output tokens/s")
    axs[1].legend()
    save(fig, "homogeneous")

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    for ax, name in zip(axs, WORKLOADS, strict=True):
        for label, title in (("nearby", "Nearby A100"), ("remote", "Distant H100")):
            curve(ax, [r for r in rows[2] if r["workload"] == name and r["policy"] == label],
                  "remote_gbps", "output_tps", title, color=COLORS[label])
        ax.set(xscale="log", xlabel="Remote residual bandwidth (Gbit/s)",
               ylabel="Output tokens/s", title=TITLES[name])
        ax.legend()
    save(fig, "heterogeneous")

    for metric, ylabel, output in (("search_s", "Allocation wall time (s)", "runtime"),
                                    ("gap_dp_pct", "Heuristic gap vs DP (%)", "gap")):
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.15), layout="constrained")
        for ax, name in zip(axs, WORKLOADS, strict=True):
            study = [r for r in rows[3] if r["workload"] == name]
            for policy in ("heuristic", "dp") if metric == "search_s" else ("heuristic",):
                choices = [r for r in study if r["policy"] == policy]
                completed = [r for r in choices if r.get("dp_status", r["status"]) != "timeout"]
                timed = [r for r in choices if r.get("dp_status", r["status"]) == "timeout"]
                # On the runtime plot, only DP's own timeout status matters.
                if metric == "search_s" and policy == "heuristic":
                    completed, timed = choices, []
                curve(ax, completed, "available", metric, policy.title(), color=COLORS[policy])
                curve(ax, timed, "available", metric, "Timeout incumbent" if metric != "search_s"
                      else "DP timed out", color=COLORS["dp"], style="x")
            ax.set(xscale="log", xlabel="Available GPUs", ylabel=ylabel, title=TITLES[name])
            ticks = sorted({r["available"] for r in study})
            ax.set_xticks(ticks, labels=ticks)
            ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
            if metric == "search_s":
                ax.set_yscale("log")
            else:
                ax.axhline(0, color="#84929F", linewidth=.8)
            ax.legend(fontsize=8)
        save(fig, output)

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, name in zip(axs, WORKLOADS, strict=True):
        for label in ("heuristic", "dp", "hybrid"):
            curve(ax, [r for r in rows[4] if r["workload"] == name and r["policy"] == label
                       and r["switch_cost_s"] == 1], "job_size", "completion_s",
                  label.title(), color=COLORS[label],
                  style={"heuristic": "-o", "dp": "--s", "hybrid": ":^"}[label])
        ax.set(xscale="log", yscale="log", xlabel="Job size (requests)",
               ylabel="Total completion time (s)", title=TITLES[name])
        ax.legend()
    save(fig, "jobs")


if __name__ == "__main__":
    main()
