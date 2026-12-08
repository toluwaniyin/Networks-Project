"""Four experiments on topology-aware placement and allocation cost."""

import argparse
import csv
import json
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from ..allocator import PlacementProblem, Search, baseline, dynamic_program, heuristic
from ..calibration.clos_profiles import MODEL, gpu
from ..config import Allocation
from ..simulator import SwitchPlan, simulate_stream
from ..topology import clos
from ..workloads import sample_requests

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("summarization", "decode")
SEEDS = (5820, 5821, 5822)
SLOTS = 8
BUDGET = 768
LEVELS = (0, .25, .5, .75, .9, .95, .99)
SELECTION_LEVELS = (*LEVELS, .995, .9995, .9999)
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


def measure(problem, choice, requests, *, run=None, **labels):
    row = dict(labels, status=choice.status, candidates=choice.inspected, search_s=choice.runtime)
    allocation = choice.allocation
    if allocation is None:
        return row
    run = run or simulate_stream(allocation, problem.topology, MODEL, requests, SLOTS)
    m = run.metrics
    row.update(gpus=allocation.gpu_ids, layers=allocation.layer_counts,
               surrogate_s=problem.score(allocation), output_tps=m.output_tokens_per_second,
               achieved_rps=m.requests_per_second, mean_latency_s=m.mean_request_latency_seconds,
               p95_s=m.p95_request_latency_seconds, completion_s=m.makespan_seconds)
    return row


def pair_search(problem, alternative, requests):
    """Find the best simulated two-stage split and order for one candidate."""
    started = perf_counter()
    best = run = None
    evaluated = 0
    for a, b in permutations(("g000", alternative)):
        for k in range(1, problem.capacities[a] + 1):
            n = MODEL.num_layers - k
            if not 1 <= n <= problem.capacities[b]:
                continue
            allocation = Allocation((a, b), (k, n))
            trial = simulate_stream(allocation, problem.topology, MODEL, requests, SLOTS)
            evaluated += 1
            if run is None or trial.metrics.output_tokens_per_second > run.metrics.output_tokens_per_second:
                best, run = allocation, trial
    return Search(best, evaluated, "complete", perf_counter() - started), run


def network_experiment(name, pairs, mixed, local_load, remote_load, uplink, rate, n):
    topology = controlled_fabric(mixed, local_load, remote_load, uplink)
    problem = PlacementProblem(topology, MODEL, pairs, SLOTS)
    requests = sample_requests(pairs, n, seed=SEEDS[0], arrival_rate=rate)
    rows = []
    for alternative, label in (("g001", "nearby"), ("g008", "remote")):
        choice, run = pair_search(problem, alternative, requests)
        rows.append(measure(problem, choice, requests, run=run, workload=name, policy=label,
                            local_load=local_load, remote_load=remote_load, offered_rps=rate,
                            remote_gbps=uplink * (1 - remote_load) / 1e9, uplink_gbps=uplink / 1e9))
    return rows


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


def selection_experiment(name, pairs, mixed, load, rate, n):
    topology = selection_fabric(mixed, load)
    problem = PlacementProblem(topology, MODEL, pairs, SLOTS)
    requests = sample_requests(pairs, n, seed=SEEDS[0], arrival_rate=rate)
    choices = (("heuristic", heuristic(problem, budget=BUDGET)),
               ("dp", dynamic_program(problem, timeout=2)),
               ("compute", baseline(problem, "compute")),
               ("network", baseline(problem, "network")))
    candidates = [dict(id=device.id, type=device.gpu_type, rack=i // 8,
                       memory_bytes=device.memory_capacity_bytes,
                       max_layers=problem.capacities[device.id])
                  for i, device in enumerate(topology.gpus) if topology.is_available(device.id)]
    rows = []
    for policy, choice in choices:
        row = measure(problem, choice, requests, workload=name, policy=policy,
                      cluster="heterogeneous" if mixed else "homogeneous", congestion=load,
                      residual_gbps=100 * (1 - load), seed=SEEDS[0], offered_rps=rate,
                      request_count=n, available_gpus=candidates)
        if choice.allocation is not None:
            order = choice.allocation.gpu_ids
            row["paths"] = [dict(source=a, destination=b, edges=topology.physical_paths[a, b],
                                 residual_gbps=topology.link(a, b).bandwidth_bits_per_second / 1e9)
                            for a, b in zip(order, order[1:])]
        rows.append(row)
    return rows


def search_experiment(name, pairs, count, seed, rate, n):
    topology = scattered_fabric(count, seed)
    started = perf_counter()
    problem = PlacementProblem(topology, MODEL, pairs, SLOTS)
    setup = perf_counter() - started
    requests = sample_requests(pairs, n, seed=seed, arrival_rate=rate)
    choices = [("heuristic", None, heuristic(problem, budget=BUDGET))]
    if count <= 16:
        choices.append(("dp", None, dynamic_program(problem, timeout=2 if count <= 12 else .25)))
    choices.extend((label, None, baseline(problem, label)) for label in ("compute", "network"))
    choices.extend(("random", s, baseline(problem, "random", seed=s)) for s in (31, 32, 33))
    rows = [measure(problem, choice, requests, workload=name, policy=label, seed=seed,
                    random_seed=rseed, available=count, cluster=len(topology.gpus), setup_s=setup,
                    offered_rps=rate) for label, rseed, choice in choices]
    dp = next((r for r in rows if r["policy"] == "dp"), {})
    if dp.get("output_tps"):
        for row in rows:
            if row.get("output_tps"):
                row["gap_dp_pct"] = 100 * (1 - row["output_tps"] / dp["output_tps"])
                row["dp_status"] = dp["status"]
    return rows


def job_setup(pairs, topology=None):
    topology = topology if topology is not None else scattered_fabric(10, SEEDS[0])
    problem = PlacementProblem(topology, MODEL, pairs, SLOTS)
    h, d = heuristic(problem, budget=BUDGET), dynamic_program(problem, timeout=2)
    pilot = sample_requests(pairs, 64, seed=SEEDS[0] + 1000)
    rh, rd = (simulate_stream(choice.allocation, problem.topology, MODEL, pilot, SLOTS)
              .metrics.output_tokens_per_second for choice in (h, d))
    return problem, h, d, rh, rd


def jobs(name, pairs, context, count, cost, *, record_drain=False):
    problem, h, d, rh, rd = context
    expected = mean(g for _, g in pairs)
    rate = 1.8 * max(rh, rd) / expected
    requests = sample_requests(pairs, count, seed=SEEDS[0], arrival_rate=rate)
    # The first eight requests are queued at submission. The rest follow the
    # original exponential interarrival sequence from time zero.
    initial = min(SLOTS, len(requests))
    offset = requests[initial - 1].arrival
    requests = tuple(replace(r, arrival=max(0, r.arrival - offset)) for r in requests)
    plan = SwitchPlan(h.runtime + d.runtime, d.allocation, rh, rd, expected, cost)
    runs = []
    for label, choice, switch in (("heuristic", h, None), ("dp", d, None), ("hybrid", h, plan)):
        if label == "hybrid" and (rd <= rh or h.allocation == d.allocation):
            old = runs[0][1]
            reason = ("dp_after_completion" if plan.ready_at > old.metrics.makespan_seconds else
                      "same_allocation" if h.allocation == d.allocation else "no_improvement")
            run = replace(old, decision=reason)
        else:
            run = simulate_stream(choice.allocation, problem.topology, MODEL, requests, SLOTS,
                                  deploy_at=choice.runtime, switch=switch)
        runs.append((label, run))
    rows = []
    for (label, run), choice in zip(runs, (h, d, h), strict=True):
        rows.append(measure(problem, choice, requests, run=run, workload=name, policy=label,
                            job_size=count, backlog=initial, offered_rps=rate, switch_cost_s=cost,
                            dp_ready_s=plan.ready_at, dp_runtime_s=d.runtime, seed=SEEDS[0],
                            pilot_heuristic_tps=rh, pilot_dp_tps=rd,
                            started_before_dp=sum(t < plan.ready_at for t in run.admission.values()),
                            decision=run.decision, switch_at_s=run.switch_at,
                            predicted_savings_s=run.predicted_savings,
                            actual_savings_s=runs[0][1].metrics.makespan_seconds - run.metrics.makespan_seconds))
        if record_drain:
            rows[-1].update(
                congestion=.9995, residual_mbps=50,
                drained_at_s=run.drained_at,
                drain_s=run.drained_at - plan.ready_at if run.drained_at is not None else None,
                reconfiguration_s=(run.switch_at - run.drained_at
                                   if run.switch_at is not None else None),
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--switch-cost", type=float, default=1.)
    parser.add_argument("--only", choices=("1", "2", "3", "4", "selection", "hybrid-stress"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = "hybrid_stress" if args.only == "hybrid-stress" else "core"
    data = args.output / (f"{target}_smoke.jsonl" if args.smoke else f"{target}_results.jsonl")
    done = {record["key"] for record in map(json.loads, data.read_text().splitlines())} if data.exists() else set()

    def run(key, function):
        if key not in done:
            print(key, flush=True)
            with data.open("a") as file:
                file.write(json.dumps(dict(key=key, rows=function())) + "\n")

    if args.only == "hybrid-stress":
        pairs = load_pairs("summarization")
        load = .9995
        context = job_setup(pairs, selection_fabric(True, load))

        for count in ((10,) if args.smoke else (10, 100, 1000, 10000)):
            run(f"4/hybrid-stress/{count}/{args.switch_cost}",
                lambda: jobs("summarization", pairs, context, count, args.switch_cost, record_drain=True))
        return

    for name in WORKLOADS:
        pairs = load_pairs(name)
        # Reuse the previously measured overloaded arrival rates from the
        # 256-request, 8-candidate capacity pilot.
        rate = {"summarization": 1.3473866279690117, "decode": .2947322039541147}[name]
        n = 8 if args.smoke else 40
        if name == "summarization" and args.only in (None, "1"):
            for local, remote in product((0., .99), LEVELS[:1] if args.smoke else LEVELS):
                run(f"1/{local}/{remote}", lambda: network_experiment(name, pairs, False, local, remote, 100e9, rate, n))
        if args.only in (None, "2"):
            # Four decades of residual bandwidth. Nominal rates and loads
            # are explicit; the local candidate's path is always clear.
            points = [(100, 0.), (100, .9), (100, .99), (10, .95), (10, .99),
                      (10, .995), (1, .99), (.1, .99)]
            for uplink, remote in points[:1] if args.smoke else points:
                run(f"2/{name}/{uplink}/{remote}",
                    lambda: network_experiment(name, pairs, True, 0, remote, uplink * 1e9, rate, n))
        for group, mixed in (("1", False), ("2", True)):
            if args.only in (None, group, "selection"):
                levels = SELECTION_LEVELS[:1] if args.smoke else SELECTION_LEVELS
                for load in levels:
                    run(f"{group}/selection/{name}/{load}",
                        lambda: selection_experiment(name, pairs, mixed, load, rate, n))
        if args.only in (None, "3"):
            for count, seed in product((4,) if args.smoke else (4, 6, 8, 10, 12, 16, 32, 64),
                                       SEEDS[:1] if args.smoke else SEEDS):
                run(f"3/{name}/{count}/{seed}",
                    lambda: search_experiment(name, pairs, count, seed, rate, n))
        if args.only in (None, "4"):
            sizes = (10,) if args.smoke else (10, 100, 1000, 10000)
            keys = [f"4/{name}/{count}/{args.switch_cost}" for count in sizes]
            if any(key not in done for key in keys):
                context = job_setup(pairs)
                for key, count in zip(keys, sizes, strict=True):
                    run(key, lambda: jobs(name, pairs, context, count, args.switch_cost))


if __name__ == "__main__":
    main()
