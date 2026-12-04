# Phase 6 experiments

Run all eight experiments on a CPU from the directory that contains the `simulator/` package. Use Python 3.11 or newer and install NumPy and Matplotlib in that environment.

```bash
python3 -m pip install numpy matplotlib
python3 -m simulator.experiments
```

To run one experiment, name its module. Use `--output-dir` to write to a different parent directory.

```bash
python3 -m simulator.experiments.bandwidth_sweep --output-dir ./experiment-output
```

The default output is `simulator/results/` for CSVs and `simulator/plots/` for vector PDFs and 300 dpi PNGs. Rerunning the same experiment replaces its files. Optimization runtimes are wall-clock measurements and vary by machine and run.

| Experiment | CSV | Figure |
| --- | --- | --- |
| Network bandwidth | [Results](../results/bandwidth_sweep.csv) | [PDF](../plots/bandwidth_sweep.pdf) |
| One-way network latency | [Results](../results/latency_sweep.csv) | [PDF](../plots/latency_sweep.pdf) |
| GPU compute heterogeneity | [Results](../results/compute_sweep.csv) | [PDF](../plots/compute_sweep.pdf) |
| Workload sensitivity | [Results](../results/workload_sweep.csv) | [PDF](../plots/workload_sweep.pdf) |
| Heuristic versus exhaustive search | [Results](../results/optimality_gap.csv) | [PDF](../plots/optimality_gap.pdf) |
| Pipelines versus replicas | [Results](../results/replicas.csv) | [PDF](../plots/replicas.pdf) |
| GPU selection phase diagram | [Results](../results/phase_diagram.csv) | [PDF](../plots/phase_diagram.pdf) |
| All-strategy comparison | [Results](../results/strategy_comparison.csv) | [PDF](../plots/strategy_comparison.pdf) |

## Scenarios and comparisons

The sweeps use synthetic profiles to control each variable independently. At relative speed `s`, the timing grid uses `(0.00010 + 0.000004 × batch × context) / s` prefill seconds per layer and `(0.00016 + 0.000025 × batch + 0.00000010 × batch × context) / s` decode seconds per layer. The simulator interpolates these tabulated timings. These constants are scenario definitions. Published measurements and their validation are in the calibration directory. [Scenario definitions](_scenarios.py) · [Calibration sources](../calibration/sources.md)

The default optional-GPU scenario has six layers, 500 million parameters, 32 requests, 384 prompt tokens, 16 output tokens, batch size two and four concurrent microbatches. Relative GPU speeds A/B/C are 1.0/0.65/1.8. GPU memories are 1.35/0.85/0.78 GB with a 32 MB runtime reserve on each GPU. A–B links are 6 Gbit/s with 100 µs one-way propagation. By default, links incident to C are 4 Gbit/s with 100 µs propagation. The sweeps vary only their named factors. Both directions use the same settings in these controlled scenarios.

For the bandwidth, latency, compute, and phase-diagram experiments, two complete exact searches compare the highest-throughput placements that require and exclude C. The throughput change is `100 × (include_throughput / exclude_throughput − 1)`. The unrestricted optimum is the maximum of the two, so making C available cannot reduce it. Latency columns describe the throughput-winning placements. Pipeline GPU IDs and matching layer counts are pipe-delimited in the CSV. Negative changes indicate that requiring C would hurt throughput in that scenario.

The workload experiment varies one factor at a time around a prefill-heavy reference of 1,024 prompt tokens and four output tokens and a decode-heavy reference of 128 prompt tokens and 64 output tokens. The plots show the best exact pipeline. The CSV also includes replica metrics on the same pool.

The exact-search comparison uses seeds 1729–1740, alternating three- and four-GPU topologies and a five-layer model. Each seed determines GPU speed, memory, bandwidth, latency and missing directed links. A directed chain is retained to ensure an ordered path through the pool. The heuristic uses a 30-simulation reference budget and a six-simulation stress test. Optimality gaps use completed exact optima.

The replica experiment keeps the same three GPUs and request stream within each comparison. Model depth varies from two to ten layers with proportional parameter count. Per-GPU memory is varied between 0.65 and 1.2 GB. Connectivity ranges from no links to a fully connected pool at 1 or 20 Gbit/s. The exact pipeline can choose a single GPU. Replicas run one active microbatch per eligible GPU under the same global concurrency limit. Blank CSV metrics and crosses at zero on the plot represent infeasibility.

## Findings

- **Bandwidth.** The throughput lead changes between the sampled rates of 1 and 2 Gbit/s. At 1 Gbit/s the best placement requiring C delivers about 847 output tokens/s, compared with 978 without C. At 2 Gbit/s it delivers 1,269 output tokens/s and lowers p95 request latency from 523 to 403 ms. [Bandwidth results](../results/bandwidth_sweep.csv)
- **Latency.** At 4 Gbit/s and the default relative speed, the best placement requiring C wins at 1 ms one-way latency and loses at 2.5 ms. Its p95 request latency rises from 398 to 752 ms across those two points. [Latency results](../results/latency_sweep.csv)
- **GPU compute.** With C's links fixed at 4 Gbit/s, the inclusion benefit changes sign between 0.25× and 0.40× GPU A's compute speed. At 0.40×, C joins a three-stage pipeline with only one layer. Across the joint grid, requiring C improves throughput in 44 of 100 sampled settings. [Compute results](../results/compute_sweep.csv) · [Phase diagram](../plots/phase_diagram.pdf)
- **Workload.** Increasing batch size from one to eight raises exact pipeline throughput from about 2,355 to 6,681 output tokens/s for the decode-heavy reference. The prefill-heavy reference peaks at batch size two among the sampled sizes, at about 276 output tokens/s. [Workload results](../results/workload_sweep.csv)
- **Search.** At 30 simulations the heuristic matches the completed exact optimum in all 12 seeded cases. It uses a median of 12.5 full simulations versus 67.5 for exhaustive search. At six simulations it misses on two seeds, by 5.49% and 22.86%. [Optimality-gap results](../results/optimality_gap.csv)
- **Replicas.** Replicas deliver higher throughput in every sampled case where both strategies fit. At 0.65 GB/GPU and about 333 million parameters, full replicas cannot fit. A pipeline is feasible with connectivity and reaches about 2,491 output tokens/s at 20 Gbit/s. The disconnected configuration is infeasible at that model size. [Replica results](../results/replicas.csv)

The crossovers are brackets between sampled points. The outputs are simulations under the assumed profiles and scheduler. End-to-end measurements on a matching deployed topology would be needed to establish hardware thresholds.

The final paper compares all four baselines, the heuristic, and exact pipeline search on the same three scenarios. It also analyzes the added utilization, latency, and memory-feasibility columns. [Final report source](../report/main.tex)
