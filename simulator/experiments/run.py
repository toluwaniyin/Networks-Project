"""Reproduce the measurement-based experiments alongside the original results."""
import argparse
import json
import platform
from dataclasses import replace
from itertools import chain, permutations, product
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from ..allocator import PlacementProblem, Search, dynamic_program, exhaustive_physical, heuristic
from ..recovery import STRATEGIES, recover
from ..calibration.clos_profiles import MODEL
from ..calibration.vidur_profiles import validation_points
from ..config import Allocation, GPU, ModelConfig
from ..profiles import ComputeProfile, ProfilePoint
from ..simulator import Departure, SwitchPlan, simulate_stream
from ..topology import clos
from ..workloads import sample_requests
from .scenarios import (
    BUDGET, ROOT, SLOTS, WORKLOADS, controlled_fabric, load_pairs, scattered_fabric, selection_fabric,
)

SEED = 5820
LAYOUT_SEEDS = (113, 139, 191, 227, 281)
STREAM_SEEDS = (307, 367, 419, 461, 509)
GROUP_SEED = 607
NETWORK = ((10, 0), (25, 0), (100, 0), (400, 0), (1, 0),
           (100, .5), (100, .9), (100, .95), (100, .99),
           (100, .995), (100, .9995), (100, .9999), (10, .99), (1, .99))
ROBUST_LOADS = (0, .95, .9995)
MODEL_TIMING = "vidur"
STANDARD_REQUESTS = 32
ROBUST_REQUESTS = 24
ROBUST_RATES = {"summarization": 4., "decode": .75}
DEPARTURE_REQUESTS = 64
DEPARTURE_FRACTIONS = (.3, .7)
# Assumed per-GPU weight load rates from host memory, local or remote storage.
STORAGE_BPS = (100e9, 25e9, 10e9)
# Historical 10-request stress trace recorded in hybrid_stress_results.jsonl.
STRESS_ARRIVAL_RATE = .7784613635442468


def timed(function, *args, **kwargs):
    start = process_time()
    result = function(*args, **kwargs)
    return result, process_time() - start


def candidates(topology):
    return {g.id: g.gpu_type for g in topology.gpus if topology.is_available(g.id)}


def result(problem, search, run, cpu=None):
    info = dict(status=search.status, inspected=search.inspected,
                search_wall_s=search.runtime, search_cpu_s=cpu)
    if search.allocation is None:
        return info
    placement = search.allocation
    network = [problem.topology.link(a, b) for a, b in zip(placement.gpu_ids, placement.gpu_ids[1:])]
    info.update(gpus=placement.gpu_ids, layers=placement.layer_counts,
                gpu_types=[problem.topology.gpu(g).gpu_type for g in placement.gpu_ids],
                logical_objective_s=problem.score(placement),
                physical_objective_s=problem.score(placement, physical=True),
                bottleneck_path_gbps=min((link.bandwidth_bits_per_second / 1e9 for link in network),
                                         default=None),
                includes_rack0=not set(placement.gpu_ids).isdisjoint(
                    gpu.id for gpu in problem.topology.gpus[:8]))
    if run is not None:
        metrics = run.metrics
        info.update(tps=metrics.output_tokens_per_second, completion_s=metrics.makespan_seconds,
                    ttft_s=metrics.mean_time_to_first_token_seconds,
                    first_token_s=min(run.first_token.values()),
                    decode_s_per_token=metrics.mean_time_per_output_token_seconds,
                    compute_calls=metrics.compute_calls,
                    extrapolated_calls=metrics.extrapolated_compute_calls)
    return info


def simulate(problem, placement, requests, *, concurrency=SLOTS, **kwargs):
    return simulate_stream(placement, problem.topology, problem.model, requests, concurrency,
                           batch_size=problem.batch_size, **kwargs)


def algorithm_rows(problem, requests, *, exhaustive=False, concurrency=SLOTS):
    choices = [
        ("heuristic", timed(heuristic, problem, budget=BUDGET)),
        ("dp", timed(dynamic_program, problem, timeout=2)),
        ("physical", timed(heuristic, problem, budget=BUDGET, physical=True)),
    ]
    if exhaustive:
        choices.append(("exhaustive", timed(exhaustive_physical, problem)))
    runs = {}
    rows = []
    for algorithm, (search, cpu) in choices:
        if search.allocation is not None and search.allocation not in runs:
            runs[search.allocation] = simulate(problem, search.allocation, requests, concurrency=concurrency)
        rows.append(dict(algorithm=algorithm, **result(problem, search, runs.get(search.allocation), cpu)))
    return rows


def controlled(problem, requests, exhaustive=False):
    rows = []
    for second, label in (("g001", "local"), ("g008", "remote")):
        options = []
        start_wall = perf_counter()
        start_cpu = process_time()
        for order in permutations(("g000", second)):
            if exhaustive:
                placements = (
                    Allocation(order, (first, MODEL.num_layers - first))
                    for first in range(1, problem.capacities[order[0]] + 1)
                    if 1 <= MODEL.num_layers - first <= problem.capacities[order[1]]
                )
            else:
                placement = problem.balanced(order)
                placements = () if placement is None else (placement,)
            for placement in placements:
                run = simulate(problem, placement, requests)
                options.append((run.metrics.output_tokens_per_second, placement, run))
        _, placement, run = max(options, key=lambda option: option[0])
        search = Search(placement, len(options), "complete", perf_counter() - start_wall)
        rows.append(dict(algorithm=label, **result(problem, search, run, process_time() - start_cpu)))
    return rows


def grouped_pairs(pairs):
    return [pairs[i] for i in np.random.default_rng(GROUP_SEED).permutation(len(pairs))]


def network_rows(name, pairs, uplink, load, batch, timing, *, pilot=False, mixed=True):

    n = 12 if pilot else STANDARD_REQUESTS
    requests = sample_requests(pairs, n, seed=SEED)
    pair_topology = controlled_fabric(mixed, 0, load, uplink * 1e9, timing=timing)
    topology = selection_fabric(mixed, load, uplink=uplink * 1e9, timing=timing)
    grouping = grouped_pairs(pairs) if batch > 1 else None
    pair_problem = PlacementProblem(pair_topology, MODEL, pairs, SLOTS,
                                    batch_size=batch, batch_pairs=grouping)
    problem = PlacementProblem(topology, MODEL, pairs, SLOTS, batch_size=batch, batch_pairs=grouping)
    for kind, fabric, rows in (
        ("controlled", pair_topology, controlled(pair_problem, requests, exhaustive=pilot)),
        ("selection", topology, algorithm_rows(problem, requests)),
    ):
        for row in rows:
            yield dict(experiment="pilot" if pilot else "network", kind=kind, workload=name,
                       timing=timing, mixed=mixed, uplink_gbps=uplink, congestion=load,
                       residual_gbps=uplink * (1 - load), batch=batch, seed=SEED,
                       requests=n, candidates=candidates(fabric), **row)


def job_requests(pairs, count, seed, rate):
    requests = sample_requests(pairs, count, seed=seed, arrival_rate=rate)
    backlog = min(SLOTS, count)
    offset = requests[backlog - 1].arrival
    return tuple(replace(r, arrival=max(0., r.arrival - offset)) for r in requests)


def robust_rows(pools, *, fill=False):
    """With ``fill``, run only the pipeline-fill variants on the same layouts and streams."""
    for workload, load, layout_seed in product(WORKLOADS, ROBUST_LOADS, LAYOUT_SEEDS):
        pairs = pools[workload]
        topology = selection_fabric(True, load, timing=MODEL_TIMING, layout_seed=layout_seed)
        problem = PlacementProblem(topology, MODEL, pairs, SLOTS, batch_size=4,
                                   batch_pairs=grouped_pairs(pairs), fill_aware=fill)
        # Placement depends on the training pool and topology. Cache the actual
        # searches across streams and rerun the simulator for each stream.
        if fill:
            choices = {
                "fill_physical": timed(heuristic, problem, budget=BUDGET, physical=True),
                "fill_dp": timed(dynamic_program, problem, timeout=2),
            }
        else:
            choices = {
                "heuristic": timed(heuristic, problem, budget=BUDGET),
                "dp": timed(dynamic_program, problem, timeout=2),
                "physical": timed(heuristic, problem, budget=BUDGET, physical=True),
            }
        for stream_seed in STREAM_SEEDS:
            rate = ROBUST_RATES[workload]
            requests = job_requests(pairs, ROBUST_REQUESTS, stream_seed, rate)
            runs = {}
            for algorithm, (choice, cpu) in choices.items():
                if choice.allocation is not None and choice.allocation not in runs:
                    runs[choice.allocation] = simulate(problem, choice.allocation, requests)
                yield dict(experiment="robust", workload=workload, congestion=load,
                           residual_gbps=100 * (1 - load), batch=4, requests=ROBUST_REQUESTS,
                           layout_seed=layout_seed, stream_seed=stream_seed, arrival_rate=rate, backlog=SLOTS,
                           candidates=candidates(topology), algorithm=algorithm,
                           **result(problem, choice, runs.get(choice.allocation), cpu))


def departure_rows(pools):
    """One GPU of the initial placement leaves partway through a job."""
    fabrics = [(f"selection-{load}", selection_fabric(True, load, timing=MODEL_TIMING))
               for load in (0, .9995)]
    fabrics += [(f"scattered-{n}", scattered_fabric(n, SEED, timing=MODEL_TIMING)) for n in (12, 16, 24)]
    for (layout, topology), workload in product(fabrics, WORKLOADS):
        pairs = pools[workload]
        problem = PlacementProblem(topology, MODEL, pairs, SLOTS, batch_size=4,
                                   batch_pairs=grouped_pairs(pairs), fill_aware=True)
        table = {}
        build, build_cpu = timed(dynamic_program, problem, timeout=30, table=table)
        initial = heuristic(problem, budget=BUDGET, physical=True).allocation
        requests = job_requests(pairs, DEPARTURE_REQUESTS, SEED, ROBUST_RATES[workload])
        base = simulate(problem, initial, requests)
        rates = {}
        for fraction, gpu, storage, strategy in product(DEPARTURE_FRACTIONS, initial.gpu_ids,
                                                        STORAGE_BPS, STRATEGIES):
            at = fraction * base.metrics.makespan_seconds
            # The scheduler knows how many admitted or queued requests are unfinished;
            # later arrivals are counted too, as if the job size is known.
            remaining = sum(t > at for t in base.completion.values())
            found = recover(problem, initial, gpu, strategy, storage_bps=storage, table=table,
                            remaining=remaining)
            row = dict(experiment="departure", layout=layout, workload=workload, batch=4,
                       requests=DEPARTURE_REQUESTS, seed=SEED, candidates=candidates(topology),
                       initial_gpus=initial.gpu_ids, initial_layers=initial.layer_counts,
                       baseline_completion_s=base.metrics.makespan_seconds,
                       baseline_tps=base.metrics.output_tokens_per_second,
                       table_status=build.status, table_cpu_s=build_cpu, table_size=len(table),
                       departed=gpu, departed_at=at, fraction=fraction, remaining=remaining,
                       strategy=strategy, storage_gbps=storage / 1e9,
                       search_s=found.search_s, reload_s=found.reload_s,
                       layers_loaded=found.layers_loaded, layers_from_peers=found.layers_from_peers)
            if found.allocation is None:
                yield dict(row, feasible=False)
                continue
            replacement = found.allocation
            if replacement not in rates:
                rates[replacement] = simulate(problem, replacement, requests).metrics.output_tokens_per_second
            run = simulate(problem, initial, requests,
                           departure=Departure(at, gpu, replacement, found.delay))
            yield dict(row, feasible=True, gpus=replacement.gpu_ids, layers=replacement.layer_counts,
                       gpu_types=[topology.gpu(g).gpu_type for g in replacement.gpu_ids],
                       replacement_tps=rates[replacement],
                       completion_s=run.metrics.makespan_seconds,
                       tps=run.metrics.output_tokens_per_second,
                       restarted_requests=run.restarted_requests,
                       recovered_at=run.recovered_at)


def optimum_rows(pools):
    for name, load in product(WORKLOADS, (0, .99, .9995)):
        pairs = pools[name]
        topology = selection_fabric(True, load, timing=MODEL_TIMING)
        topology = replace(topology, available_gpu_ids=frozenset(
            ("g001", "g004", "g008", "g017", "g020", "g023")
        ))
        problem = PlacementProblem(topology, MODEL, pairs, SLOTS, batch_size=4,
                                   batch_pairs=grouped_pairs(pairs))
        requests = sample_requests(pairs, STANDARD_REQUESTS, seed=SEED)
        for row in algorithm_rows(problem, requests, exhaustive=True):
            yield dict(experiment="optimum", workload=name, congestion=load, seed=SEED,
                       batch=4, candidates=candidates(topology), **row)


def contention_rows():
    model = ModelConfig(4, 400, 64, 4, 2, 16, 2, 2, 2)
    profile = ComputeProfile("synthetic", (ProfilePoint(1, 8, 1, .01),))
    # Lexicographic order alternates racks. Equal path rates and zero
    # propagation make all orders tie under the original objective.
    ids = ("g000", "g002", *(f"filler{i}" for i in range(6)), "g001", "g003")
    available = frozenset(("g000", "g001", "g002", "g003"))
    devices = tuple(GPU(g, "synthetic", 10_000, profile, profile) for g in ids)
    topology = clos(devices, racks=2, access_bps=8192, uplink_bps=8192,
                    access_latency=0, uplink_latency=0, available=available)
    problem = PlacementProblem(topology, model, [(8, 1)], SLOTS)
    requests = sample_requests([(8, 1)], 64, seed=SEED)
    settings = dict(experiment="contention", candidates=candidates(topology),
                    access_bps=8192, uplink_bps=8192, seed=SEED, requests=64)
    for row in algorithm_rows(problem, requests, exhaustive=True):
        yield dict(settings, **row)
    for order in permutations(sorted(available)):
        placement = problem.balanced(order)
        run = simulate(problem, placement, requests)
        row = result(problem, Search(placement, 1, "enumerated", 0.), run)
        row["search_wall_s"] = None
        yield dict(settings, algorithm="enumerated", **row)


def job_rows(name, pairs, topology, timing, *, stress=False):
    start = perf_counter()
    problem, setup_cpu = timed(PlacementProblem, topology, MODEL, pairs, SLOTS)
    setup_wall = perf_counter() - start
    h, h_cpu = timed(heuristic, problem, budget=BUDGET)
    size = len(problem.ids)
    # CPU budget is a wall-clock deadline for the serial CPU search.
    budget = 2. if size <= 12 else .5
    d, d_cpu = timed(dynamic_program, problem, timeout=budget)
    pilot = sample_requests(pairs, 64, seed=SEED + 1000)
    rh = simulate(problem, h.allocation, pilot).metrics.output_tokens_per_second
    # A budgeted search can legitimately return no feasible incumbent.
    rd = simulate(problem, d.allocation, pilot).metrics.output_tokens_per_second if d.allocation else None
    expected = mean(g for _, g in pairs)
    offered = STRESS_ARRIVAL_RATE if stress else 1.8 * max(rh, rd or 0.) / expected
    loading = 1.
    ready = h.runtime + d.runtime
    plan = (SwitchPlan(ready, d.allocation, rh, rd, expected, loading)
            if d.allocation else None)
    for count in ((10,) if stress else (10, 256)):
        requests = job_requests(pairs, count, SEED, offered)
        backlog = min(SLOTS, count)
        runs = {}
        for policy, choice, switch in (
            ("heuristic", h, None), ("dp", d, None), ("hybrid", h, plan),
            ("drain-aware", h, replace(plan, drain_aware=True, output_pool=tuple(g for _, g in pairs))
             if plan else None),
        ):
            run = (simulate(problem, choice.allocation, requests, deploy_at=choice.runtime, switch=switch)
                   if choice.allocation is not None else None)
            runs[policy] = run
            savings = runs["heuristic"].metrics.makespan_seconds - run.metrics.makespan_seconds if run else None
            yield dict(experiment="job", workload=name, timing=timing, stress=stress,
                       pool=size, job_size=count, backlog=backlog, arrival_rate=offered,
                       candidates=candidates(topology), network_overrides={
                           f"{a}->{b}": link.background for (a, b), link in topology.physical_links.items()
                           if link.background
                       }, algorithm=policy, seed=SEED, layout_seed=None if stress else SEED,
                       pilot_seed=SEED + 1000, heuristic_pilot_tps=rh, dp_pilot_tps=rd,
                       dp_status=d.status, dp_layers=d.allocation.layer_counts if d.allocation else None,
                       dp_gpus=d.allocation.gpu_ids if d.allocation else None,
                       dp_cpu_s=d_cpu, dp_wall_s=d.runtime, dp_budget_wall_s=budget,
                       setup_cpu_s=setup_cpu, setup_wall_s=setup_wall,
                       drain_forecast_seed=0, drain_forecast_samples=64,
                       optimization_wall_s=(h.runtime + d.runtime if policy in {"hybrid", "drain-aware"}
                                            else choice.runtime),
                       optimization_cpu_s=(h_cpu + d_cpu if policy in {"hybrid", "drain-aware"}
                                           else (d_cpu if policy == "dp" else h_cpu)),
                       decision=(run.decision if plan or policy in {"heuristic", "dp"} else
                                 "no_dp_incumbent") if run else None,
                       dp_ready_s=ready, switch_at_s=run.switch_at if run else None,
                       drain_s=(run.drained_at - ready if run and run.drained_at is not None else None),
                       loading_config_s=loading,
                       predicted_savings_s=run.predicted_savings if run else None,
                       predicted_drain_penalty_s=run.predicted_drain_penalty if run else None,
                       realized_savings_s=savings, **result(problem, choice, run, d_cpu if policy == "dp" else h_cpu))


def communication_rows(pools, conditions):
    activate = MODEL.bytes_per_activation * MODEL.hidden_dimension
    for name, pairs in pools.items():
        for batch in (1, 2, 4, 8):
            shuffled = grouped_pairs(pairs)
            groups = [shuffled[i:i + batch] for i in range(0, len(pairs), batch)]
            prefill = activate * mean(p for p, _ in pairs)
            decode = activate * mean(g - 1 for _, g in pairs)
            passes = sum(max(g for _, g in group) for group in groups) / len(pairs)
            for uplink, load in conditions:
                residual = uplink * (1 - load)
                path = min(200, residual)
                yield dict(experiment="communication", workload=name, batch=batch,
                           uplink_gbps=uplink, congestion=load, residual_gbps=residual,
                           path_gbps=path, prefill_bytes=prefill, decode_bytes=decode,
                           total_bytes=prefill + decode,
                           prefill_bytes_per_group=prefill * len(pairs) / len(groups),
                           decode_bytes_per_group=decode * len(pairs) / len(groups),
                           bytes_per_output_token=(prefill + decode) / mean(g for _, g in pairs),
                           passes_per_request=passes, serial_s=8 * (prefill + decode) / (path * 1e9),
                           propagation_s=passes * 14e-6, local_propagation_s=passes * 4e-6,
                           local_serial_s=8 * (prefill + decode) / 200e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("pilot", "network", "network-tail", "robust", "optimum", "job", "profiles",
                                                    "communication", "departure", "robust-fill"))
    parser.add_argument("--stress-only", action="store_true", help="run only the severe job replay")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.stress_only and args.section != "job":
        parser.error("--stress-only requires the job section")
    args.output.mkdir(parents=True, exist_ok=True)
    pools = {name: load_pairs(name) for name in WORKLOADS}
    section = args.section
    sources = [dict(experiment="metadata", platform=platform.platform(), machine=platform.machine(),
                    python=platform.python_version(), numpy=np.__version__, concurrency=SLOTS,
                    heuristic_budget=BUDGET, profile_manifest="calibration/vidur/manifest.json",
                    empirical_pools="results/clos_workloads.json", activation_bytes=16384,
                    access_gbps=200, access_latency_s=2e-6, uplink_latency_s=5e-6,
                    grouping_seed=GROUP_SEED, timing=MODEL_TIMING)]
    if section == "profiles":
        rows = validation_points()
    elif section == "optimum":
        rows = chain(optimum_rows(pools), contention_rows())
    elif section == "robust":
        rows = robust_rows(pools)
    elif section == "robust-fill":
        rows = robust_rows(pools, fill=True)
    elif section == "departure":
        rows = departure_rows(pools)
    elif section == "communication":
        conditions = set()
        for label in ("network", "network-tail"):
            with (args.output / f"validity_{label}.jsonl").open() as file:
                conditions.update((row["uplink_gbps"], row["congestion"])
                                  for row in map(json.loads, file) if row["experiment"] == "network")
        rows = communication_rows(pools, sorted(conditions))
    elif section == "job":
        def jobs():
            sizes = () if args.stress_only else (8, 12, 16, 20, 24)
            for name, size in product(WORKLOADS, sizes):
                yield from job_rows(name, pools[name], scattered_fabric(size, SEED, timing=MODEL_TIMING),
                                    MODEL_TIMING)
            for timing in ("baseline", MODEL_TIMING):
                yield from job_rows("summarization", pools["summarization"],
                                    selection_fabric(True, .9995, timing=timing), timing, stress=True)
        rows = jobs()
    else:
        def networks():
            if section == "pilot":
                for name, load, batch in product(WORKLOADS, (0, .9995), (1, 4)):
                    yield from network_rows(name, pools[name], 100, load, batch, MODEL_TIMING, pilot=True)
                return
            if section == "network-tail":
                for name, batch in product(WORKLOADS, (1, 4)):
                    yield from network_rows(name, pools[name], .1, .99, batch, MODEL_TIMING)
                for batch in (1, 4):
                    for residual in (1., 10 ** .25, 10 ** .5, 10 ** .75):
                        yield from network_rows("decode", pools["decode"], 100,
                                                1 - residual / 100_000, batch, MODEL_TIMING)
                for name, residual in product(WORKLOADS, (1., 5.6234132519, 100.)):
                    yield from network_rows(name, pools[name], 100,
                                            1 - residual / 100_000, 1, "baseline")
                return
            for name, batch in product(WORKLOADS, (1, 4)):
                anchor = []
                for uplink, load in NETWORK:
                    rows = list(network_rows(name, pools[name], uplink, load, batch, MODEL_TIMING))
                    yield from rows
                    if uplink == 100:
                        anchor.append((rows[0]["residual_gbps"], rows[1]["tps"] > rows[0]["tps"]))
                # Refine observed changes of winner at fixed nominal capacity.
                for (high, a), (low, b) in zip(anchor, anchor[1:]):
                    if a != b:
                        for residual in np.geomspace(high, low, 5)[1:-1]:
                            yield from network_rows(name, pools[name], 100, float(1 - residual / 100),
                                                    batch, MODEL_TIMING)
            for name, load, batch in product(WORKLOADS, (0, .99, .9995), (1, 4)):
                yield from network_rows(name, pools[name], 100, load, batch, MODEL_TIMING, mixed=False)
            for name, load in product(WORKLOADS, (0, .99, .9995, .9999)):
                yield from network_rows(name, pools[name], 100, load, 1, "baseline")
            for name, load, batch in product(WORKLOADS, (0, .99), (2, 8)):
                yield from network_rows(name, pools[name], 100, load, batch, MODEL_TIMING)
        rows = networks()
    suffix = "job_stress" if section == "job" and args.stress_only else section
    path = args.output / f"validity_{suffix}.jsonl"
    with path.open("w", buffering=1) as file:
        for row in sources:
            file.write(json.dumps(row) + "\n")
        for row in rows:
            file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
