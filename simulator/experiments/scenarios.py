"""Shared workload pools and Clos layouts for both experiment suites."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

from ..calibration.clos_profiles import gpu
from ..topology import clos

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("summarization", "decode")
SEEDS = (5820, 5821, 5822)
SLOTS = 8
BUDGET = 768
LEVELS = (0, .25, .5, .75, .9, .95, .99)
SELECTION_GPUS = {1: "H100", 4: "H100", 8: "A100", 11: "L4", 14: "T4",
                  17: "H100", 20: "A100", 23: "V100"}


def load_pairs(name):
    with (ROOT / "results" / f"clos_{name}_pairs.csv").open() as file:
        return [(int(r["prompt"]), int(r["output"])) for r in csv.DictReader(file)]


def controlled_fabric(mixed, local_load, remote_load, uplink, *, timing="baseline"):
    devices = tuple(gpu(f"g{i:03}", "A100" if mixed and i == 1 else "H100", timing=timing)
                    for i in range(16))
    overrides = {}
    for a, b, load in (("g001", "tor:0", local_load), ("tor:1", "spine:1", remote_load)):
        overrides[a, b] = overrides[b, a] = load
    return clos(devices, racks=2, available=frozenset({"g000", "g001", "g008"}),
                uplink_bps=uplink, overrides=overrides)


def scattered_fabric(count, seed, *, timing="baseline"):
    rng = np.random.default_rng(seed)
    size = 16 * ((count + 7) // 8)
    ids = [f"g{i:03}" for i in range(size)]
    devices = tuple(gpu(g, "H100" if i % 2 == 0 else "A100", timing=timing) for i, g in enumerate(ids))
    available = frozenset(rng.choice(ids, count, replace=False))
    congestion = {}
    for rack, spine in product(range(size // 8), range(2)):
        a, b = f"tor:{rack}", f"spine:{spine}"
        congestion[a, b] = congestion[b, a] = float(rng.choice(LEVELS))
    return clos(devices, racks=size // 8, available=available, overrides=congestion)

def selection_fabric(mixed, load, *, timing="baseline", uplink=100e9, layout_seed=None):
    """Vary both rack-0 uplinks while leaving rack 1 to rack 2 clear."""
    types = SELECTION_GPUS
    if layout_seed is not None:
        shuffled = np.random.default_rng(layout_seed).permutation(tuple(types.values()))
        types = dict(zip(types, shuffled, strict=True))
    devices = tuple(gpu(f"g{i:03}", types.get(i, "H100") if mixed else "H100", timing=timing)
                    for i in range(24))
    available = frozenset(devices[i].id for i in SELECTION_GPUS)
    overrides = {}
    for spine in ("spine:0", "spine:1"):
        overrides["tor:0", spine] = overrides[spine, "tor:0"] = load
    return clos(devices, available=available, overrides=overrides, uplink_bps=uplink)

