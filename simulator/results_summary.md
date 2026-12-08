# Results from the four paper experiments

## Workloads

The simulator samples complete pairs and generates independent Poisson arrivals. CNN/DailyMail output lengths come from reference highlights tokenized with `cl100k_base`. Azure lengths are from the conversation and code trace files, filtered to positive input up to 512 tokens, at least 256 generated tokens and at least twice as many output as input tokens. Both pools exclude pairs whose total exceeds 4,096 tokens. Azure uses the first two million rows per trace file. The conversation download timed out after retrieving enough data to include that prefix. [Sources, statistics and checksums](results/clos_workloads.json) · [CNN/DailyMail paper](https://aclanthology.org/K16-1028/) · [Azure trace paper](https://arxiv.org/abs/2408.00741)

| Workload | Pairs | Mean input | Mean output | Median input / output | p95 input / output | Max input / output |
|---|---:|---:|---:|---:|---:|---:|
| CNN/DailyMail summarization | 1,500 | 863.6 | 67.7 | 772 / 63 | 1,784 / 116 | 2,405 / 492 |
| Azure decode-heavy subset | 1,170 | 88.4 | 536.0 | 34 / 498 | 313 / 1,118 | 506 / 3,812 |

## Main result. Allocation across eight available GPUs

Both allocators could choose any subset without an anchor. The available IDs were `g001, g004` on rack 0, `g008, g011, g014` on rack 1 and `g017, g020, g023` on rack 2. Both rack 0 spine links were swept in both directions. Rack 1 could still reach rack 2 on a clear route. Both workloads ran with 40 requests and fixed Poisson streams (seed 5820). The stress points at 99.5%, 99.95%, and 99.99% leave 500, 50, and 10 Mbit/s on the affected 100 Gbit/s links.

| Available pool | Workload | Heuristic / DP at 0% (tokens/s) | Heuristic / DP at 99.99% (tokens/s) | Membership change |
|---|---|---:|---:|---|
| All H100 | CNN/DailyMail | 56.27 / 56.27 | 50.95 / 50.95 | Both drop the two rack 0 H100s at 50 Mbit/s |
| All H100 | Azure | 53.37 / 53.37 | 47.14 / 47.14 | Both drop the two rack 0 H100s at 10 Mbit/s |
| Mixed | CNN/DailyMail | 37.80 / 37.81 | 26.15 / 26.38 | DP drops rack 0 at 50 Mbit/s. Heuristic drops it at 10 Mbit/s after a different intermediate selection. |
| Mixed | Azure | 35.17 / 35.17 | 31.27 / 31.27 | Both keep the same eight GPUs and layer counts across the sweep |

Both methods kept all eight GPUs through the standard 0–99% sweep in all four cases. An unchanged set can still mask order changes. For example, the homogeneous heuristic moved rack 0 from the beginning of the pipeline at 0% to the end at 25% while keeping 10 layers per stage. Once the homogeneous allocations excluded rack 0, each remaining GPU took 13 or 14 layers.

At 50 Mbit/s on mixed CNN/DailyMail, the heuristic kept three H100s (27/27/26 layers), including two on the congested rack, and achieved **15.74 tokens/s**. DP found a six-stage path using only racks 1 and 2 and achieved **26.38 tokens/s**. That placement had a lower surrogate service time as well (1.90 vs. 2.44 s/request). This is a miss by the bounded heuristic on this case. At 10 Mbit/s the heuristic also chose those six GPUs, in a different order. Mixed Azure retained the extra compute throughout. Under the surrogate, GPU stage demand was still larger than the affected boundary demand at 10 Mbit/s. CNN/DailyMail's longer prompts send more prefill activation bytes and make its placements more sensitive to the network.

Smaller devices could participate without hosting the same number of layers as an H100. At zero congestion, the mixed DP assigned 16 layers per H100, 11 per A100, 6 to V100, and 2 each to L4 and T4. The memory ceiling was 7 layers on each 16 GB device, 11–12 on the L4, and 41–42 on the 80 GB devices. The network-only baseline consistently chose the two same-rack H100s, yielding 24.46 and 23.90 tokens/s on CNN/DailyMail and Azure, respectively. Compute-only kept all eight GPUs in each case but fell to 5.06 tokens/s in homogeneous CNN/DailyMail and 4.89 tokens/s in mixed CNN/DailyMail at 10 Mbit/s. Median heuristic search time across the four settings was 3.0–4.2 ms per setting, versus 14.3–16.2 ms for DP. These results describe one fixed layout, one paired stream per workload, and the timing assumptions above.

[GPU selection heatmap](plots/core_selection_heatmap.pdf) · [Throughput versus congestion](plots/core_selection_throughput.pdf) · [GPU profile sources](calibration/sources.md) · [Raw results](results/core_results.jsonl)

## Pairwise control 1. Identical H100s

With clear local access, the nearby pipeline delivered 24.456 tokens/s and the remote pipeline fell from 24.455 to 23.989 tokens/s across the remote congestion sweep. With local access at 99% utilization, the nearby pipeline fell to 24.264 tokens/s. The remote pipeline led at 95% remote utilization (24.400 tokens/s) and fell behind at 99% (23.989 tokens/s). All these placements used a 40/40 layer split. Contention and serialization on the remote route changed which identical GPU was preferable. [Clos diagram](plots/core_topology.pdf) · [Homogeneous comparison](plots/core_homogeneous.pdf)

## Pairwise control 2. Nearby A100 versus remote H100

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


### Targeted hybrid run at 50 Mbit/s

This follow-up uses the mixed CNN/DailyMail case where the three-stage heuristic placement was slower than the six-stage DP placement. The first eight requests were queued at submission and later requests arrived at the existing job protocol's Poisson rate, about 0.78 requests/s. An independent 64-request pilot estimated 16.91 tokens/s for the heuristic and 29.29 for DP. The measured allocations took 2.00 and 13.92 ms, respectively.

| Requests | Heuristic only (s) | DP only (s) | Hybrid (s) | Hybrid time saved vs heuristic (s) |
|---:|---:|---:|---:|---:|
| 10 | 40.35 | 24.43 | 42.23 | -1.88 |
| 100 | 416.19 | 236.11 | 250.74 | +165.46 |
| 1,000 | 4,056.66 | 2,300.06 | 2,313.06 | +1,743.60 |
| 10,000 | 40,421.86 | 22,942.18 | 22,954.15 | +17,467.71 |

The hybrid switched in all four jobs. The eight requests it had admitted took **30.78 s** to drain after DP returned, followed by the configured **1.00 s** reconfiguration delay. The simulator traced that drain through request completion. The reconfiguration delay is a model input. On the 10-request job, the rule predicted a 2.39 s gain and the hybrid instead lost 1.88 s to heuristic-only. On longer jobs it beat heuristic-only, while **DP-only finished first at every size**. The measured DP search took milliseconds and the hybrid's initial work ran for tens of seconds on a slower placement before it could switch. [Raw targeted results](results/hybrid_stress_results.jsonl)

## Supplemental checks

From the directory containing `simulator/`, run `python -m simulator.experiments.extra_checks` to regenerate [extra_checks.jsonl](results/extra_checks.jsonl). Run `python -m simulator.experiments.make_heatmap` to render the [paper heatmap](plots/core_selection_heatmap_paper.pdf) from the committed core results.

- **Exhaustive validation.** The three-GPU, four-block correctness fixture yielded 39 feasible ordered partitions. Exhaustive enumeration and completed DP both gave a minimum of 0.060 s/request. This comparison establishes exactness for the fixture's bottleneck surrogate. Simulated end-to-end throughput is a separate objective.
- **Heuristic failure at 50 Mbit/s.** On the original mixed CNN/DailyMail layout, the heuristic chose `[g001, g004, g017]` with blocks `[27, 27, 26]` and a surrogate score of 2.439712 s/request. DP chose `[g008, g011, g014, g017, g020, g023]` with blocks `[19, 3, 3, 29, 19, 7]` and scored 1.900992 s/request. All four budgets (768, 1536, 3072, 6144) screened 145 candidate orders and returned the same heuristic allocation and score. The best of the 43 feasible immediate neighboring orders, each scored with its balanced block partition, tied the heuristic's score. The heuristic stopped at a local minimum over that neighborhood with budget remaining.
- **Layout checks.** Two seeded GPU shuffles, two workloads, four congestion levels (0%, 99%, 99.95%, 99.99%), and two policies yielded 32 simulations. Each workload used 40 requests with Poisson arrivals at 1.347 requests/s for CNN/DailyMail and 0.295 requests/s for Azure. Both algorithms used all eight GPUs at 0% and 99%. For CNN/DailyMail at 99.95% congestion, DP excluded Rack 0 in both layouts. With seed 5821, the heuristic delivered 15.26 versus DP's 26.67 output tokens/s, a 42.8% loss. With seed 5822, both delivered about 43.5 output tokens/s. Both algorithms used all eight GPUs for Azure at every tested point. The layout and request-stream seed vary together, so throughput differences between seeds cannot isolate the effect of layout.
