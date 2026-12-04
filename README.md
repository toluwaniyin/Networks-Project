# Topology-Aware GPU Selection and Model Partitioning for Distributed LLM Inference

This CPU-only Python simulator models inference across GPUs with different compute speeds, memory capacities, and network links. It compares which GPUs to use, their pipeline order, how many contiguous transformer layers to assign to each, and when independent model replicas deliver higher throughput. The primary metric is aggregate generation throughput in output tokens per second.

## Install and test

From the repository root, use Python 3.11 or newer. The simulator and calibration validator use the standard library. NumPy and Matplotlib generate experiment figures, and pytest runs the tests. The default workflow requires no GPUs, CUDA, model downloads, or cloud infrastructure.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib pytest
python -m pytest -q tests simulator/tests
```

## Simulate and optimize a placement

Run this example from the repository root. The example JSON files use synthetic compute and network values.

```sh
python - <<'PY'
from simulator.config import Allocation, load_topology, load_workload
from simulator.optimization.exhaustive import exhaustive_search
from simulator.optimization.heuristic import optimality_gap_percent, topology_aware_search
from simulator.pipeline import simulate_pipeline

topology = load_topology("configs/synthetic_topology.json")
model, workload = load_workload("configs/synthetic_workload.json")
fixed = simulate_pipeline(Allocation(("gpu-a", "gpu-b"), (4, 4)), topology, model, workload)
exact = exhaustive_search(topology, model, workload, search_budget=100)
heuristic = topology_aware_search(topology, model, workload, search_budget=30)
gap = optimality_gap_percent(heuristic, exact)

print(f"Fixed split: {fixed.output_tokens_per_second:.2f} output tokens/s")
print(f"Fixed split p95 latency: {fixed.p95_request_latency_seconds:.3f} s")
if heuristic.best:
    print(f"Heuristic placement: {heuristic.best.allocation}")
    print(f"Heuristic throughput: {heuristic.best.output_tokens_per_second:.2f} output tokens/s")
if gap is not None:
    print(f"Gap to exact optimum: {gap:.2f}%")
PY
```

The exhaustive optimizer reports separate throughput and mean-latency winners. A truncated search returns best-so-far results. The heuristic uses the busiest resource's estimated service demand to screen neighboring placements and accepts changes that increase simulated throughput. The baseline module compares all-GPU, compute-only, network-only, and independent-replica strategies. [Optimization code](simulator/optimization)

## Reproduce calibration and experiments

```sh
python -m simulator.calibration.validate
python -m simulator.experiments
```

- Calibration uses published Helix per-layer timing curves for A100, L4, and T4 GPUs and Oracle GPU-to-GPU RDMA measurements. Across held-out points, the GPU curves had mean absolute percentage errors of 1.71–4.52%, and the network fit had 2.58%. These are within-source component checks. The Helix decode curve lacks a cache-length dimension, and end-to-end hardware validation remains open. [Sources, assumptions, and optional profiler](simulator/calibration/sources.md) · [Held-out predictions](simulator/calibration/validation_results.csv)
- Seven synthetic experiments cover bandwidth, latency, GPU compute speed, workload, heuristic optimality, pipelines versus replicas, and the optional-GPU phase diagram. The checked-in experiment run produced 222 scenario records. The heuristic matched the exhaustive optimum on all 12 sampled topologies. The study compares placements requiring an optional GPU with placements excluding it. The unrestricted optimizer can choose either. [Experiment report](simulator/experiments/README.md) · [CSV results](simulator/results) · [Figures](simulator/plots)

## Simulator assumptions

- **Scheduling.** All requests arrive at time zero. Fixed-size microbatches enter up to the configured concurrency limit, and the last microbatch can be partial. Prefill emits the first output token. Each subsequent decode pass traverses the same stages before that microbatch can start its next pass. GPU compute and directed-link transfers use separate FIFO resources. Independent resources can overlap. Links are occupied for the full transfer duration. The model omits shared NIC and switch contention, return-token transfers, dynamic batching, and tensor parallelism.
- **Compute.** Prefill and decode have separate timing profiles. Batch/context profiles interpolate per-layer seconds and scale by the assigned layer count. Estimates outside the profiled range are flagged. The calibrated Helix profiles use aggregate prefill or decode tokens as their timing axis. All profiles assume approximately homogeneous transformer layers.
- **Communication.** Transfer time in seconds is `one_way_latency_seconds + 8 * payload_bytes / bandwidth_bits_per_second`. Prefill payload bytes are `batch_size * prompt_length * hidden_dimension * bytes_per_activation`. Decode sends `batch_size * hidden_dimension * bytes_per_activation` per step. Each adjacent GPU pair needs a direct forward link. Reverse links can have different costs or be absent.
- **Memory.** Stage weight bytes are `ceil(total_parameters * bytes_per_weight * stage_layers / num_layers)`. KV-cache bytes are `2 * active_requests * context_length * stage_layers * num_kv_heads * head_dimension * bytes_per_kv_element`. Feasibility uses `prompt_length + generation_length` as the maximum context, the configured concurrency capped by the total request count for pipeline residency, and one microbatch per replica. GPU memory must fit weights, KV cache, and the configured runtime reserve.
- **Metrics.** The simulator reports makespan, output tokens/s, requests/s, mean and p95 request latency, time to first token, time per output token, and GPU and link utilization. Request latency and time to first token include admission wait. Time per output token averages the interval after the first token over subsequent output tokens.
