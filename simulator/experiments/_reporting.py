"""Common Matplotlib settings for the paper figures."""


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDE2E7",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return plt


def figure_topology(plt):
    """Draw the two-rack Clos control used in both reports."""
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
        ax.plot([x, u], [y, v], color="#B5483D" if selected else "#9AA9B7",
                linewidth=2 if selected else 1.3, zorder=0)
    for label, (x, y) in positions.items():
        ax.text(x, y, label, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.45", facecolor="#EDF3F7", edgecolor="#617687"))
    ax.text(1, -.1, "Two racks · eight GPUs per rack · three available", ha="center")
    return fig
