# Results from the four paper experiments

## Workloads

The simulator samples complete pairs and generates independent Poisson arrivals. CNN/DailyMail output lengths come from reference highlights tokenized with `cl100k_base`. Azure lengths are from the conversation and code trace files, filtered to positive input up to 512 tokens, at least 256 generated tokens and at least twice as many output as input tokens. Both pools exclude pairs whose total exceeds 4,096 tokens. Azure uses the first two million rows per trace file. The conversation download timed out after retrieving enough data to include that prefix. [Sources, statistics and checksums](results/clos_workloads.json) · [CNN/DailyMail paper](https://aclanthology.org/K16-1028/) · [Azure trace paper](https://arxiv.org/abs/2408.00741)

| Workload | Pairs | Mean input | Mean output | Median input / output | p95 input / output | Max input / output |
|---|---:|---:|---:|---:|---:|---:|
| CNN/DailyMail summarization | 1,500 | 863.6 | 67.7 | 772 / 63 | 1,784 / 116 | 2,405 / 492 |
| Azure decode-heavy subset | 1,170 | 88.4 | 536.0 | 34 / 498 | 313 / 1,118 | 506 / 3,812 |

## 1. Identical H100s

With clear local access, the nearby pipeline delivered 24.456 tokens/s and the remote pipeline fell from 24.455 to 23.989 tokens/s across the remote congestion sweep. With local access at 99% utilization, the nearby pipeline fell to 24.264 tokens/s. The remote pipeline led at 95% remote utilization (24.400 tokens/s) and fell behind at 99% (23.989 tokens/s). All these placements used a 40/40 layer split. Contention and serialization on the remote route changed which identical GPU was preferable. [Clos diagram](plots/core_topology.pdf) · [Homogeneous comparison](plots/core_homogeneous.pdf)

## 2. Nearby A100 versus remote H100

The two earlier implementations covered remote residual bandwidth down to 1 Gbit/s. The current sweep extended to 1 Mbit/s with the same GPU profiles and clear local access. Both workloads crossed over, at different bandwidths.

| Workload | Nearby A100 (tokens/s) | Remote H100 at 1 Gbit/s | Sampled crossover bracket |
|---|---:|---:|---|
| CNN/DailyMail | 17.185 | 23.989 | 50–100 Mbit/s. Remote delivered 13.451 and 17.651 tokens/s. |
| Azure | 16.935 | 23.889 | 1–10 Mbit/s. Remote delivered 6.410 and 22.465 tokens/s. |

These are brackets from sampled points. The crossover values come from a deliberately broad bandwidth stress test. CNN/DailyMail sends more prompt activation bytes per request than the Azure subset. The larger residual bandwidth needed to preserve the H100 lead is consistent with that difference. [Mixed-GPU comparison](plots/core_heterogeneous.pdf)

## 3. Heuristic versus DP

Both workloads used three availability/congestion seeds. At 10 candidates, median heuristic search took 7.2 ms for both workloads. Median DP time was 84.3 ms for CNN/DailyMail and 81.6 ms for Azure. At 12 candidates, heuristic medians were 14.4 and 14.2 ms versus 421 and 438 ms for DP. All six 16-candidate DP runs timed out with incumbents at 250 ms. At 64 candidates, the bounded heuristic took 15.4 and 14.9 ms on median. These are search times after common problem setup.

Across the 15 completed-DP comparisons per workload, the median signed throughput gap was **0%**. The range was **−12.76% to +0.45%** for CNN/DailyMail (3.31 pp SD) and **−0.326% to +0.019%** for Azure (0.085 pp SD). The negative values mean the heuristic achieved more simulated throughput. DP is exact for its bottleneck-service surrogate when it finishes. It can lose in the simulator because physically shared links, arrival gaps, and autoregressive scheduling affect throughput beyond that surrogate. Timeout incumbents are marked separately.

At 10 available GPUs, mean rates across seeds for heuristic / DP / compute-only / network-only were 50.91 / 48.96 / 47.58 / 16.47 tokens/s for CNN/DailyMail and 58.44 / 58.38 / 58.33 / 17.17 for Azure. Random averaged 28.11 ± 12.61 and 32.59 ± 18.86 tokens/s, respectively, across nine allocations per workload. [Search runtime](plots/core_runtime.pdf) · [Throughput gap](plots/core_gap.pdf)

## 4. Short and long jobs

The hybrid admitted eight requests before DP completed in every default case. There was no switch at the 1 s reconfiguration delay. The CNN/DailyMail DP allocation had lower independently estimated throughput. The Azure DP allocation was slightly faster in calibration (83.3183 vs 83.3179 tokens/s). That projected benefit was smaller than the 1 s assumed delay at every tested size.

| Workload | Requests | Heuristic (s) | DP (s) | Hybrid (s) |
|---|---:|---:|---:|---:|
| CNN/DailyMail | 10 | 12.499 | 12.589 | 12.499 |
| CNN/DailyMail | 100 | 112.362 | 112.462 | 112.362 |
| CNN/DailyMail | 1,000 | 1,076.011 | 1,076.234 | 1,076.011 |
| CNN/DailyMail | 10,000 | 10,723.567 | 10,724.658 | 10,723.567 |
| Azure | 10 | 88.889 | 88.962 | 88.889 |
| Azure | 100 | 578.757 | 578.828 | 578.757 |
| Azure | 1,000 | 5,737.444 | 5,737.493 | 5,737.444 |
| Azure | 10,000 | 59,412.860 | 59,412.729 | 59,412.860 |

In a separate 10-request Azure sensitivity check with zero configured switching delay, the rule predicted only 0.000059 s of savings and switched. The drain paused admission, and the realized job was 52.95 s slower than heuristic-only. The simple rule therefore needs a switching cost that represents the admission pause when the estimated gain is small.

The earlier hybrid jobs began with an empty queue and sometimes switched before the first arrival. This version starts inference before background DP finishes, uses a new scattered pool, and applies a single throughput-based rule at DP completion. Those changes account for differences from the previous job results. The earlier two-stage paper run used a fixed workload. The current controlled sweeps sample empirical paired lengths and Poisson arrivals, so their absolute rates differ while the homogeneous reversal persists. The fabric, GPU proxies and request dependencies carry over from the broader evaluation. [Job completion](plots/core_jobs.pdf) · [Raw results](results/core_results.jsonl) · Historical comparisons are preserved on the `archive/pre-cleanup-65820` branch.
