"""Reproduce the historical exhaustive, heuristic-neighborhood, and layout checks."""

import argparse
import json
from dataclasses import replace
from itertools import combinations, permutations, product
from math import isclose
from pathlib import Path

import numpy as np

from ..allocator import PlacementProblem, _neighbor_orders, dynamic_program, heuristic
from ..calibration.clos_profiles import MODEL, gpu
from ..config import Allocation
from ..workloads import sample_requests
from ._validation_fixture import MODEL as FIXTURE_MODEL, fabric
from .baseline import measure
from .scenarios import ROOT, SELECTION_GPUS, SLOTS, load_pairs, selection_fabric


def placement(problem, allocation):
    return dict(gpus=allocation.gpu_ids, layers=allocation.layer_counts,
                surrogate_s=problem.score(allocation))


def completed_dp(problem):
    result = dynamic_program(problem, timeout=2)
    if result.status != "complete":
        raise RuntimeError(f"Supplement requires completed DP, got {result.status}")
    return result


def exhaustive_check():
    problem = PlacementProblem(
        fabric(available=frozenset({"g0", "g8", "g16"}), background=.9),
        FIXTURE_MODEL, [(3, 2), (10, 4)], 1,
    )
    placements = []
    for size in range(1, len(problem.ids) + 1):
        for order in permutations(problem.ids, size):
            if any(edge not in problem.links for edge in zip(order, order[1:])):
                continue
            for cuts in combinations(range(1, FIXTURE_MODEL.num_layers), size - 1):
                bounds = (0, *cuts, FIXTURE_MODEL.num_layers)
                layers = tuple(b - a for a, b in zip(bounds, bounds[1:]))
                if all(n <= problem.capacities[g] for g, n in zip(order, layers, strict=True)):
                    placements.append(placement(problem, Allocation(order, layers)))
    dp = placement(problem, completed_dp(problem).allocation)
    minimum = min(row["surrogate_s"] for row in placements)
    if not isclose(dp["surrogate_s"], minimum):
        raise AssertionError("Completed DP differs from exhaustive surrogate minimum")
    return dict(check="exhaustive", feasible_count=len(placements), placements=placements,
                exhaustive_min_s=minimum, dp=dp)


def heuristic_check(pairs):
    problem = PlacementProblem(selection_fabric(True, .9995), MODEL, pairs, SLOTS)
    sweep = []
    for budget in (768, 1536, 3072, 6144):
        result = heuristic(problem, budget=budget)
        sweep.append(dict(budget=budget, candidates=result.inspected, status=result.status,
                          **placement(problem, result.allocation)))
    neighbors = []
    for order in dict.fromkeys(_neighbor_orders(sweep[0]["gpus"], problem.ids)):
        candidate = problem.balanced(order)
        if candidate is not None:
            neighbors.append(placement(problem, candidate))
    return dict(check="heuristic_failure", workload="summarization", congestion=.9995,
                residual_mbps=50, heuristic=sweep[0], dp=placement(problem, completed_dp(problem).allocation),
                neighbors=neighbors, feasible_neighbors=len(neighbors),
                best_neighbor_s=min(row["surrogate_s"] for row in neighbors), budget_sweep=sweep)


def layout_checks(pairs_by_workload):
    for seed in (5821, 5822):
        types = np.random.default_rng(seed).permutation(list(SELECTION_GPUS.values()))
        layout = {f"g{i:03}": kind for i, kind in zip(SELECTION_GPUS, types.tolist(), strict=True)}
        for (workload, rate), load in product(
            (("summarization", 1.347), ("decode", .295)), (0., .99, .9995, .9999)
        ):
            template = selection_fabric(True, load)
            topology = replace(template, gpus=tuple(
                gpu(device.id, layout[device.id]) if device.id in layout else device
                for device in template.gpus
            ))
            pairs = pairs_by_workload[workload]
            problem = PlacementProblem(topology, MODEL, pairs, SLOTS)
            requests = sample_requests(pairs, 40, seed=seed, arrival_rate=rate)
            for policy, choice in (("heuristic", heuristic(problem)), ("dp", completed_dp(problem))):
                yield measure(problem, choice, requests, check="layout", workload=workload,
                              policy=policy, congestion=load, seed=seed, request_seed=seed,
                              residual_mbps=100_000 * (1 - load),
                              offered_rps=rate, request_count=len(requests), gpu_layout=layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    pairs = {name: load_pairs(name) for name in ("summarization", "decode")}
    rows = [exhaustive_check(), heuristic_check(pairs["summarization"]), *layout_checks(pairs)]
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "extra_checks.jsonl"
    output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {len(rows) - 2} placement simulations and two surrogate checks to {output}")


if __name__ == "__main__":
    main()
