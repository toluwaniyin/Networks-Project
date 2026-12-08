"""Render the six paper figures from the four experiment groups."""

import json
from collections import defaultdict

from ._reporting import pyplot
from .paper import ROOT, WORKLOADS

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


def main():
    rows = defaultdict(list)
    for line in (ROOT / "results/core_results.jsonl").read_text().splitlines():
        record = json.loads(line)
        rows[int(record["key"][0])].extend(record["rows"])
    plt = pyplot()

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(ROOT / "plots" / f"core_{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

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
