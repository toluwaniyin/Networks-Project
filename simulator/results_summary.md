# Historical baseline results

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

[GPU selection heatmap](plots/baseline/core_selection_heatmap.pdf) · [Throughput versus congestion](plots/baseline/core_selection_throughput.pdf) · [GPU profile sources](calibration/sources.md) · [Raw results](results/core_results.jsonl)

## Pairwise control 1. Identical H100s

With clear local access, the nearby pipeline delivered 24.456 tokens/s and the remote pipeline fell from 24.455 to 23.989 tokens/s across the remote congestion sweep. With local access at 99% utilization, the nearby pipeline fell to 24.264 tokens/s. The remote pipeline led at 95% remote utilization (24.400 tokens/s) and fell behind at 99% (23.989 tokens/s). All these placements used a 40/40 layer split. Contention and serialization on the remote route changed which identical GPU was preferable. [Clos diagram](plots/core_topology.pdf) · [Homogeneous comparison](plots/baseline/core_homogeneous.pdf)

## Pairwise control 2. Nearby A100 versus remote H100

The two earlier implementations covered remote residual bandwidth down to 1 Gbit/s. The current sweep extended to 1 Mbit/s with the same GPU profiles and clear local access. Both workloads crossed over, at different bandwidths.

| Workload | Nearby A100 (tokens/s) | Remote H100 at 1 Gbit/s | Sampled crossover bracket |
|---|---:|---:|---|
| CNN/DailyMail | 17.185 | 23.989 | 50–100 Mbit/s. Remote delivered 13.451 and 17.651 tokens/s. |
| Azure | 16.935 | 23.889 | 1–10 Mbit/s. Remote delivered 6.410 and 22.465 tokens/s. |

These are brackets from sampled points. The crossover values come from a deliberately broad bandwidth stress test. CNN/DailyMail sends more prompt activation bytes per request than the Azure subset. The larger residual bandwidth needed to preserve the H100 lead is consistent with that difference. [Mixed-GPU comparison](plots/baseline/core_heterogeneous.pdf)

## 3. Heuristic versus DP

Both workloads used three availability/congestion seeds. At 10 candidates, median heuristic search took 7.2 ms for both workloads. Median DP time was 84.3 ms for CNN/DailyMail and 81.6 ms for Azure. At 12 candidates, heuristic medians were 14.4 and 14.2 ms versus 421 and 438 ms for DP. All six 16-candidate DP runs timed out with incumbents at 250 ms. At 64 candidates, the bounded heuristic took 15.4 and 14.9 ms on median. These are search times after common problem setup.

Across the 15 completed-DP comparisons per workload, the median signed throughput gap was **0%**. The range was **−12.76% to +0.45%** for CNN/DailyMail (3.31 pp SD) and **−0.326% to +0.019%** for Azure (0.085 pp SD). The negative values mean the heuristic achieved more simulated throughput. DP is exact for its bottleneck-service surrogate when it finishes. It can lose in the simulator because physically shared links, arrival gaps, and autoregressive scheduling affect throughput beyond that surrogate. Timeout incumbents are marked separately.

At 10 available GPUs, mean rates across seeds for heuristic / DP / compute-only / network-only were 50.91 / 48.96 / 47.58 / 16.47 tokens/s for CNN/DailyMail and 58.44 / 58.38 / 58.33 / 17.17 for Azure. Random averaged 28.11 ± 12.61 and 32.59 ± 18.86 tokens/s, respectively, across nine allocations per workload. [Search runtime](plots/baseline/core_runtime.pdf) · [Throughput gap](plots/baseline/core_gap.pdf)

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

The earlier hybrid jobs began with an empty queue and sometimes switched before the first arrival. This version starts inference before background DP finishes, uses a new scattered pool, and applies a single throughput-based rule at DP completion. Those changes account for differences from the previous job results. The earlier two-stage paper run used a fixed workload. The current controlled sweeps sample empirical paired lengths and Poisson arrivals, so their absolute rates differ while the homogeneous reversal persists. The fabric, GPU proxies and request dependencies carry over from the broader evaluation. [Job completion](plots/baseline/core_jobs.pdf) · [Raw results](results/core_results.jsonl) · Historical comparisons are preserved on the `archive/pre-cleanup-65820` branch.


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

From the directory containing `simulator/`, run `python -m simulator.experiments.validation` to regenerate [extra_checks.jsonl](results/extra_checks.jsonl). Run `python -m simulator.experiments.archive.make_heatmap` to render the [paper heatmap](plots/baseline/core_selection_heatmap_paper.pdf) from the committed core results.

- **Exhaustive validation.** The three-GPU, four-block correctness fixture yielded 39 feasible ordered partitions. Exhaustive enumeration and completed DP both gave a minimum of 0.060 s/request. This comparison establishes exactness for the fixture's bottleneck surrogate. Simulated end-to-end throughput is a separate objective.
- **Heuristic failure at 50 Mbit/s.** On the original mixed CNN/DailyMail layout, the heuristic chose `[g001, g004, g017]` with blocks `[27, 27, 26]` and a surrogate score of 2.439712 s/request. DP chose `[g008, g011, g014, g017, g020, g023]` with blocks `[19, 3, 3, 29, 19, 7]` and scored 1.900992 s/request. All four budgets (768, 1536, 3072, 6144) screened 145 candidate orders and returned the same heuristic allocation and score. The best of the 43 feasible immediate neighboring orders, each scored with its balanced block partition, tied the heuristic's score. The heuristic stopped at a local minimum over that neighborhood with budget remaining.
- **Layout checks.** Two seeded GPU shuffles, two workloads, four congestion levels (0%, 99%, 99.95%, 99.99%), and two policies yielded 32 simulations. Each workload used 40 requests with Poisson arrivals at 1.347 requests/s for CNN/DailyMail and 0.295 requests/s for Azure. Both algorithms used all eight GPUs at 0% and 99%. For CNN/DailyMail at 99.95% congestion, DP excluded Rack 0 in both layouts. With seed 5821, the heuristic delivered 15.26 versus DP's 26.67 output tokens/s, a 42.8% loss. With seed 5822, both delivered about 43.5 output tokens/s. Both algorithms used all eight GPUs for Azure at every tested point. The layout and request-stream seed vary together, so throughput differences between seeds cannot isolate the effect of layout.

# Measurement-based follow-up

The experiments above remain the historical baseline. The follow-up uses the same Clos routing, circuit-reservation semantics, request pools and 80-layer model. A100 and H100 use matched Vidur profiles. L4, T4 and V100 retain their Helix curves. Throughput, crossover and job results below are discrete-event simulation outputs. Real GPU measurements enter through the operator profiles. [Timing provenance and model assumptions](calibration/sources.md)

## Timing validation and fixed microbatches

At 864 prompt tokens, the composed one-layer prefill estimate was 7.411 ms on A100 and 2.766 ms on H100. At batch one and a 535-token KV cache, decode was 1.132 ms and 0.636 ms, respectively. At batch four, raising the uniform KV cache from 535 to 3,999 tokens changed A100 decode from 1.146 to 1.188 ms and H100 from 0.620 to 0.642 ms. Dense work dominates these small-batch examples. The H100-to-A100 comparison varies across operators and token counts.

| Held-out axis | Predictions per SKU | A100 median / p95 absolute error | H100 median / p95 absolute error |
|---|---:|---:|---:|
| Dense token count | 64 | 1.30% / 9.77% | 2.30% / 9.97% |
| Prefill prompt length | 20 | 0.90% / 8.56% | 0.95% / 7.14% |
| Decode cached length | 152 | 2.38% / 13.64% | 3.06% / 12.50% |
| Decode batch size | 158 | 5.46% / 14.42% | 6.07% / 15.79% |

The 788 predictions come from separate held-out axis splits. The p95 is the empirical order statistic at zero-based index `floor(.95 × (n − 1))`. The largest error was 34.65% for H100 dense operators. The validation measures in-grid operator error. We have no measured mixed-length batches or packed dense prefills over 4,096 tokens. Attention estimates beyond the measured endpoints use the nearest endpoint, and dense prefill above its limit projects the token throughput at the largest measured point. At clear 100 Gbit/s, the mixed physical heuristic flagged 299 of 4,760 batch-four compute-stage calls on CNN/DailyMail and 14,290 of 66,248 on Azure. Counts include Helix calls outside their grid, notably when a shrinking batch or a batch-one run uses one decode token and the Helix curve starts at two. [Figure 1](plots/validity_profiles.pdf) · [Raw validation predictions](results/validity_profiles.jsonl)

The simulator admits FIFO groups of up to 1, 2, 4 or 8 queued requests, with eight active sequences allowed across groups. A partial group starts as soon as the currently queued group fits. There is no timer waiting for arrivals. Active groups retain their membership until each prefill or decode pass traverses every stage, then remove completed sequences. Prefill produces the first output token, and every later token waits for the previous pass. Prompts are packed with separate attention sequences and no padding traffic. Decode sends one activation row per active sequence per boundary. KV admission remains conservatively reserved for eight sequences at the maximum prompt-plus-output context, with each active sequence occupying one slot. This ignores recovery of memory slack from shorter contexts when sizing a placement.

The allocator uses the same operator timing, packed payloads, surviving-sequence counts and KV reservation. It estimates full-group service by grouping the workload pool in a fixed seeded permutation, dividing total service by requests represented. One prefill plus the longest output's decode passes determine a group's propagation demand. This is a saturated-workload surrogate. Actual batches can be partial after queue gaps, and service overlap and pipeline bubbles are resolved by the simulator.

## Selection and network provisioning

The pilot used 12 requests per run and enumerated both pair orders and all feasible two-GPU layer splits at clear and 50 Mbit/s for batches one and four. The main sweep used 32 backlogged requests per workload with the same lengths for every method. It uses the allocator's minimax layer split for both GPU-pair orders and reports the better simulated rate. This isolates the capacity effect without enumerating layer splits across the entire sweep. The pilot found, for example, CNN batch-four remote throughput of 84.1 tokens/s at 100 Gbit/s and 18.8 at 50 Mbit/s. Azure's corresponding pilot rates were 98.9 and 83.6. Absolute rates vary with the request sample.

The sweep varies clear physical uplinks at 10, 25, 100 and 400 Gbit/s, with 1 Gbit/s as a low-capacity stress point. It varies background utilization independently at nominal 100 Gbit/s through 0%, 50%, 90%, 95%, 99%, 99.5%, 99.95% and 99.99%. It also includes a legacy 0.1 Gbit/s uplink at 99% utilization and several controlled refinements in the 1–10 Mbit/s tail. Most combinations use batches one and four. Batches two and eight were checked at 0% and 99% on the 100 Gbit/s fabric. The 400 Gbit/s uplink still traverses 200 Gbit/s GPU access links. Matched residual rates can behave differently in the eight-GPU experiment because changing the nominal rate changes every cross-rack path, whereas changing utilization affects only the designated rack.

| Workload and batch | Clear local A100 pair (tokens/s) | Clear remote H100 pair (tokens/s) | Sampled residual bracket (Mbit/s) | Remote rate at bracket endpoints (tokens/s) |
|---|---:|---:|---:|---:|
| CNN/DailyMail, 1 | 21.13 | 36.58 | 50–88.91 | 15.89–21.40 |
| CNN/DailyMail, 4 | 49.40 | 85.00 | 158.11–281.17 | 42.37–54.62 |
| Azure, 1 | 20.82 | 34.25 | 3.16–5.62 | 18.57–28.32 |
| Azure, 4 | 40.37 | 63.95 | 10–14.95 | 39.75–46.39 |

The local route pairs the anchor H100 with an A100. The remote route pairs it with a second H100. In the matched batch-one Helix replay the brackets were 50–100 Mbit/s for CNN/DailyMail and 1–5.62 Mbit/s for Azure. They overlap the Vidur brackets, so these sampled points leave the effect of the timing change alone on the exact pairwise crossover unresolved. The batch-four brackets are higher than their batch-one counterparts under Vidur. Across the two batch-two and batch-eight pair points, the remote H100 won down to 1 Gbit/s in both workloads.

The fixed mixed eight-GPU layout shows a separate **rack exclusion** decision. At batch one, CNN/DailyMail's original and physical heuristics first excluded rack 0 at 10 Mbit/s, with the rack still included at 50 Mbit/s. DP first excluded it at 50 Mbit/s, with inclusion at 88.91 Mbit/s. At batch four, both heuristics excluded it at 88.91 Mbit/s and included it at 158.11 Mbit/s. DP excluded it at 158.11 Mbit/s and included it at 281.17 Mbit/s. On Azure, the batch-one heuristics excluded the rack at 3.16 Mbit/s and included it at 5.62 Mbit/s, while DP excluded it at 5.62 Mbit/s and included it at 10 Mbit/s. Batch four moved those brackets to 5.62–10 Mbit/s for both heuristics and 14.95–22.36 Mbit/s for DP. The matched Helix batch-one replay retained rack 0 for Azure down through 10 Mbit/s. Original DP excluded it at 5.62 Mbit/s and both heuristics at 1 Mbit/s. The older paper's mixed Azure sweep had stopped at 10 Mbit/s, where both methods retained all eight GPUs. The matched Vidur replay already shrank to four at that rate. In the all-H100 anchor runs both workloads retained the rack down to 50 Mbit/s except CNN/DailyMail, which dropped it at 50 Mbit/s at batches one and four.

At clear 10/25/100/400 Gbit/s, mixed eight-GPU physical-heuristic throughput was 55.08/55.57/55.81/55.85 tokens/s for CNN/DailyMail batch one and 57.47/58.16/58.51/58.57 for batch four. Azure was 44.17–44.18 at batch one and 43.35–43.38 at batch four. At clear 1 Gbit/s the corresponding rates fell to 48.39, 48.63, 44.05 and 43.09. At clear 100 Gbit/s, batches 1/2/4/8 produced 55.81/55.45/58.51/54.54 on CNN/DailyMail and 44.18/45.24/43.37/35.36 on Azure. With up to eight stages, there are at most two full batch-four groups or one full batch-eight group in flight. The two-GPU pair gains therefore cannot be generalized to a longer pipeline. The eight-GPU results can also be nonmonotone when the selected placement changes. For example, CNN batch four rose from 51.59 at 281 Mbit/s to 85.08 at 158 Mbit/s when the heuristic chose two same-rack H100s. It fell to 36.46 at 88.91 Mbit/s after switching to six GPUs off rack 0. [Figure 2](plots/validity_network.pdf) · [Pilot](results/validity_pilot.jsonl) · [Provisioning sweep](results/validity_network.jsonl) · [Tail sweep](results/validity_network-tail.jsonl)

## Communication per pipeline boundary

Each activation row occupies 16,384 bytes. Prefill sends one row per prompt token, and decode sends one per token after the first output. Dividing the total bytes by the number of outputs across the pool gives bytes per output token. Packing and removing completed lanes preserves those per-request byte counts. It changes group payload size and how often propagation is paid.

| Workload | Mean prefill (MB) | Mean cumulative decode (MB) | Mean total (MB) | KB / output token | Batch-four mean prefill / decode per group (MB) |
|---|---:|---:|---:|---:|---:|
| CNN/DailyMail | 14.149 | 1.093 | 15.242 | 225.089 | 56.597 / 4.372 |
| Azure | 1.449 | 8.765 | 10.214 | 19.057 | 5.786 / 35.001 |

At group limits 1/2/4/8, cross-rack propagation demand averaged 0.948/0.572/0.336/0.196 ms per CNN/DailyMail request and 7.504/4.910/3.138/1.965 ms per Azure request. Those values use 14 µs per transfer. Local propagation is 4 µs per transfer. Serialization uses the path's residual bottleneck rate and is unchanged per request under this packing rule.

| Cross-rack path rate | CNN/DailyMail serialization per request | Azure serialization per request |
|---|---:|---:|
| 200 Gbit/s, 400 Gbit/s uplink capped by access | 0.610 ms | 0.409 ms |
| 100 Gbit/s | 1.219 ms | 0.817 ms |
| 25 Gbit/s | 4.878 ms | 3.268 ms |
| 10 Gbit/s | 12.194 ms | 8.171 ms |
| 1 Gbit/s | 121.938 ms | 81.712 ms |
| 50 Mbit/s | 2.439 s | 1.634 s |
| 10 Mbit/s | 12.194 s | 8.171 s |
| 1 Mbit/s | 121.938 s | 81.712 s |

For the Vidur pair, the batch-one remote compute-stage demand is about 1.81 s per CNN request and 13.63 s per Azure request. At batch four those estimates fall to 0.70 and 5.64 s. The matched clear local stage demands are 3.16 and 23.67 s at batch one and 1.30 and 9.98 s at batch four. A given residual bandwidth therefore consumes a larger share of the reduced computation budget after batching. CNN/DailyMail also sends substantially more prefill bytes per output token. Pipeline dependencies, actual request lengths and the admission limit control how much of the compute and communication can overlap, so those stage and boundary demands alone do not locate the measured crossover. [Per-bandwidth and per-batch values](results/validity_communication.jsonl)

## Physical-link objective

The original score is the maximum of mean stage compute demand and mean logical-boundary demand, with propagation included in the logical term. The optional score also takes the maximum aggregate directed-edge serialization demand. Each logical boundary contributes the same serialization time to every edge on its path, using the path's bottleneck residual rate. Propagation occupies no physical edge. The original subset/endpoint DP still solves only the original score when complete. A shared-link DP would need to distinguish partial paths with different directed service-demand vectors.

The four-GPU fixture forces each GPU to take one layer and gives all logical boundaries equal rates. The original heuristic and DP chose an alternating rack order whose directed uplink demand was 2 s/request versus a 1 s/request logical maximum. The physical heuristic and exhaustive search chose an order with a 1 s/request physical maximum. Across 64 requests, throughput rose from 0.500 to 0.969 tokens/s, and the exhaustive simulation over all 24 orders confirmed the faster rate. The six empirical small instances used six GPUs and enumerated all 1,956 nonempty ordered subsets. At each order the existing layer split minimizes the stage term, and the network terms are independent of the split. All three algorithms matched the minimum physical objective and the same simulated throughput in those six cases. The six-GPU exhaustive search took about 31 ms of CPU per scenario.

In the eight-GPU experiments, the physical heuristic and the original heuristic had identical simulated throughput for all 150 crossed robustness runs and across the fixed-layout provisioning sweep. This includes severe congestion. Median search CPU time across the 30 independently searched robustness cases was 4.54 ms for the original heuristic, 5.05 ms for the physical heuristic and 15.62 ms for original DP. The added score cost about 0.50 ms or 11% at the median. Search timings were recorded once per layout/workload/network scenario and shared across its five stream rows. [Figure 3](plots/validity_physical.pdf) · [Exhaustive placements and shared-edge fixture](results/validity_optimum.jsonl)

## Crossed layout and request robustness

Five independently shuffled layouts permute the same eight GPU types over the same positions. Five independent seeds per workload draw paired lengths and Poisson arrivals. Each stream has 24 requests, eight queued at time zero, followed by arrivals at 4 requests/s for CNN/DailyMail or 0.75 for Azure. Each of the 25 layout-stream combinations uses the identical request trace across methods at 0%, 95% and 99.95% on rack 0's 100 Gbit/s uplinks. All DP searches completed. The rates are medians with interquartile ranges in brackets. Signed gap is `100 × (1 − heuristic throughput / DP throughput)`. Both heuristic columns have the same gaps and throughput.

| Workload | Load | Both heuristics, tokens/s | DP, tokens/s | Heuristic gap median / worst | Rack excluded, all methods |
|---|---:|---:|---:|---:|---:|
| CNN/DailyMail | 0% | 60.04 [56.27, 61.85] | 60.04 [56.20, 61.89] | −0.05% / 0.37% | 0/25 |
| CNN/DailyMail | 95% | 58.95 [54.14, 60.00] | 59.04 [55.09, 60.91] | 0.08% / 1.89% | 0/25 |
| CNN/DailyMail | 99.95% | 55.25 [46.88, 60.58] | 55.31 [46.86, 60.59] | −0.03% / 0.31% | 25/25 |
| Azure | 0% | 72.23 [52.64, 72.61] | 72.22 [52.63, 72.61] | −0.004% / 0.015% | 0/25 |
| Azure | 95% | 72.17 [52.57, 72.54] | 72.17 [52.60, 72.54] | 0.007% / 0.092% | 0/25 |
| Azure | 99.95% | 56.42 [43.57, 63.13] | 63.14 [47.70, 63.52] | 0.04% / 11.52% | 0/25 |

To separate variation, average each layout over all five streams and each stream over all five layouts, then take the population standard deviation of those five means. For the heuristics, layout/stream SD was 0.01/2.90, 0.49/2.91 and 7.83/2.72 tokens/s on CNN/DailyMail across the three loads. On Azure it was 0.002/13.26, 0.023/13.23 and 2.85/9.87 tokens/s. For DP the corresponding CNN/DailyMail values were 0.03/2.92, 0.03/2.93 and 7.87/2.74, and the Azure values were 0.003/13.26, 0.003/13.24 and 0.002/10.60. The severe-load layout effect is pronounced on CNN/DailyMail, and the Azure streams account for appreciable variation at every load. These are descriptive effects for five seeds per factor. The raw rows contain every selected GPU ID, SKU, layer count, both seeds, and the available multiset and placement. [Figure 4](plots/validity_robustness.pdf) · [450 simulation rows](results/validity_robust.jsonl)

## Adaptive optimization

Both empirical workloads ran with 10 or 256 requests, eight queued initially and the rest arriving as a Poisson process. Each available pool size of 8, 12, 16, 20 or 24 uses the same workload stream across the four policies. Regular jobs use 1.8 times the faster pilot's request-equivalent rate from a separate 64-request calibration trace. Both timing models replay the same severe trace at its historical offered rate of 0.778 requests/s. Shared problem construction and the independent pilot rates are treated as available before submission. The measurements use native ARM64 Python. DP completed at 8 and 12 GPUs, taking about 15.6 and 425 ms of CPU, respectively. All 16, 20 and 24 GPU searches reached the 0.5 s wall budget and returned actual feasible incumbents. The simulation starts deployment or makes the candidate available using measured search wall times. A timed-out incumbent can change across machines, and the raw output records the returned placement and both CPU and wall time.

Both hybrid implementations begin with the heuristic. The DP-only case waits for the DP result before starting. On a switch, in-flight requests finish on the old pipeline and the configured loading delay is 1 s. The preserved rule reads the simulator's output lengths for already waiting requests. When those lengths represent eventual EOS rather than known output budgets, this is a partial oracle. It uses the pool mean for unarrived requests. The drain-aware policy estimates all unadmitted work from the known job size, observed arrival and admission counts, and the empirical mean output length. It estimates active completion times from the scheduled operation, current contexts, remaining path service and 64 independent residual-length draws conditional on each request's generated token count. The estimate integrates unused admission slots until the projected drain completes, capped by how many requests remain to admit. Occupied slots contribute useful work and incur no idle-slot penalty. It treats pending work as available to refill slots and approximates future per-token service with the current context and batch. Its estimated time penalty is therefore a proxy for lost overlap, with no knowledge of future arrivals or realized output lengths.

Selected results are shown in seconds. Each entry is total completion time, with mean time to first token in parentheses. The raw data include both short and long jobs for all pool sizes, first token of the job, mean time to first token, decisions, search time, loading delay, drain time, and predicted and realized savings.

| Workload and case | Heuristic only | DP only | Original hybrid | Drain-aware hybrid |
|---|---:|---:|---:|---:|
| CNN/DailyMail, 8 GPUs, 10 requests | 8.99 (1.23) | 9.01 (1.26) | 8.99 (1.23) | 8.99 (1.23) |
| CNN/DailyMail, 8 GPUs, 256 requests | 209.37 (50.90) | 206.82 (49.67) | 205.49 (49.46) | 209.37 (50.90) |
| CNN/DailyMail, 24 GPUs, 256 requests | 160.00 (37.96) | 262.23 (88.19) | 160.00 (37.96) | 160.00 (37.96) |
| Azure, 8 GPUs, 256 requests | 1105.25 (213.63) | 1105.03 (213.54) | 1105.25 (213.63) | 1105.25 (213.63) |
| Azure, 16 GPUs, 10 requests | 63.08 (2.35) | 61.96 (3.76) | 63.08 (2.35) | 63.08 (2.35) |
| Azure, 24 GPUs, 256 requests | 891.41 (171.03) | 1751.10 (569.61) | 891.41 (171.03) | 891.41 (171.03) |
| CNN/DailyMail, 10 requests at 50 Mbit/s, Helix | 40.35 (15.11) | 24.43 (3.50) | 42.23 (15.02) | 42.23 (15.02) |
| CNN/DailyMail, 10 requests at 50 Mbit/s, Vidur | 17.29 (2.49) | 19.83 (2.93) | 17.29 (2.49) | 17.29 (2.49) |

- The original hybrid was strictly fastest in the 256-request, eight-GPU CNN/DailyMail job. It predicted 1.30 s of savings and saved 3.88 s compared with heuristic-only after draining for 5.05 s and loading for 1 s. It beat DP-only by 1.33 s. The drain-aware rule estimated a 2.61 s overlap penalty and declined to switch, missing that gain.
- In the historical severe-congestion replay, original hybrid predicted a 2.39 s gain and drain-aware reduced that to 1.02 s after charging 1.36 s for the admission pause. Both still switched and both lost 1.88 s relative to heuristic-only. The measured drain was 30.78 s, during which active requests kept running. DP-only finished 15.92 s ahead of heuristic-only. With Vidur on the same ten-request case, the heuristic's placement had the higher pilot rate and both rules declined to switch. The change in this decision is attributable to the timing model and its resulting placement and pilot rates.
- Heuristic-only tied for fastest in most scenarios, including the long jobs at all three time-budgeted pool sizes. DP-only was narrowly faster on the regular eight-GPU Azure jobs and was 1.12 s faster on the short 16-GPU Azure job despite later first tokens. The drain-aware rule never strictly beat both alternatives. The slot-based estimate can reject a beneficial switch and still underestimate a harmful admission pause.

[Figure 5](plots/validity_jobs.pdf) · [88 job-policy runs](results/validity_job.jsonl)

## Reproduction

Run from the directory containing `simulator/` with NumPy, Matplotlib and pytest installed. A fresh output directory preserves the recorded results.

```sh
run_dir=$(mktemp -d)
for section in profiles pilot network network-tail communication optimum robust job; do
  python -m simulator.experiments.run "$section" --output "$run_dir" || exit
done
python -m simulator.experiments.plot --results "$run_dir" --output "$run_dir/plots"
python -m pytest -q simulator/tests
```

For the six final figures from the recorded results, run `python -m simulator.experiments.plot --output "$(mktemp -d)"`. The `baseline` and `validation` modules reproduce the historical results. [All reproduction commands](README.md)

The historical JSONL, workload pools and baseline figures are intact. The new tests cover packed activations, shrinking decode groups, partial admission, the KV reservation, agreement between simulator and allocator service, calibrated context dependence and directed shared-link demand.
