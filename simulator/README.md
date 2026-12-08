# GPU selection on a congested Clos network

We choose the GPUs, their pipeline order, and their contiguous layer counts for a 70B model. We also ask whether spending more CPU time on placement can shorten an inference job.

## Reproduce

From the directory containing `simulator/`:

```sh
python -m pip install -r requirements.txt
python -m simulator.experiments --smoke
python -m pytest -q simulator/tests
python -m simulator.experiments
python -m simulator.experiments.plot
```

The runner checkpoints one scenario at a time in `results/core_results.jsonl`. Use a single writer. Use `--only 1` through `--only 4` to run a subset, `--switch-cost SECONDS` for job sensitivity, and `--output DIR` for a fresh checkpoint. The job figure uses a 1 s switching delay. Use `--only selection` to run just the main GPU selection sweep and `python -m simulator.experiments.plot --selection-only` to render its two figures. The 10,000-request decode job is CPU-intensive. Run `python -m simulator.experiments --only hybrid-stress` for the targeted mixed CNN/DailyMail follow-up at 50 Mbit/s.

| Experiment | What changes |
|---|---|
| 1. Identical GPUs | Allocate among eight available H100s across three racks as rack 0 uplinks become congested. The nearby/remote H100 comparison remains a control. |
| 2. Mixed GPUs | Repeat the eight-GPU sweep with H100, A100, L4, T4 and V100 devices. The nearby A100 versus distant H100 bandwidth sweep remains a control. |
| 3. Allocation cost | Use 4–64 scattered GPUs, three seeds, both workloads, and random, compute-only and network-only baselines. DP has a 2 s budget through 12 candidates, a 250 ms budget at 16, and is skipped at 32 and 64. |
| 4. Short and long jobs | Compare three policies on 10–10,000 requests. Queue the first eight at submission and use Poisson arrivals for the rest. |

## Model and code

- [topology.py](topology.py) builds eight-GPU racks and two spines. Each unordered rack pair uses a fixed spine. Directed links retain `capacity × (1 − background utilization)`. A transfer reserves all links on its path for serialization at the slowest residual link rate, then adds propagation. This is a circuit approximation with shared physical contention.
- [simulator.py](simulator.py) schedules individual requests with up to eight active at once. Prefill emits the first token and each decode pass follows the preceding pass. The model reserves memory for weights, KV cache and a 2 GB GPU runtime reserve. GPU compute uses fixed Helix-derived proxies. H100 duration is A100 proxy duration divided by 2 for prefill and 1.5 for decode. Real device throughput can differ. [Calibration](calibration/sources.md)
- [allocator.py](allocator.py) scores placements by the largest mean full-request service on a GPU stage or logical pipeline boundary. The heuristic screens a bounded set of orders and balances layers. DP keeps the best boundary score per subset and final GPU and is exact for the surrogate if it finishes. Shared contention and queueing affect simulated throughput beyond that surrogate. The tests check DP against small exhaustive enumeration.
- [workloads.py](workloads.py) independently samples empirical pairs and seeded exponential interarrivals. The [workload table](results_summary.md) summarizes the CNN/DailyMail reference-length proxy and the Azure filtered pair pool. Counts and source hashes are in the [workload metadata](results/clos_workloads.json). The [preprocessing script](experiments/prepare_workloads.py) can regenerate the committed pairs from local source files with optional `pyarrow==20.0.0` and `tiktoken==0.9.0`. [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail) · [Azure trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) · [DynamoLLM](https://arxiv.org/abs/2408.00741)
- [experiments/paper.py](experiments/paper.py) runs the four comparisons. In experiment 4 the hybrid deploys after measured heuristic CPU time. A second event occurs after measured DP CPU time. The hybrid uses independent saturated pilot rates and estimates unadmitted work from the queue plus a population mean for future requests. It switches if `W / R_H > switch_cost + W / R_D`, after draining admitted requests and rechecking GPU availability. New arrivals queue during the drain and fixed delay. There is no KV migration or arrival forecasting.

The main sweep leaves 16 GPUs occupied. It varies congestion on both rack 0 ToR–spine links in both directions, leaving the rack 1–2 route, GPU access links, and arrivals fixed. It uses the original seven congestion points plus 99.5%, 99.95%, and 99.99% stress points. The allocators choose the stage count and order freely. Results record layer counts, order, directed physical paths, output throughput and allocation wall time. [Layer heatmap](plots/core_selection_heatmap.pdf) · [Throughput](plots/core_selection_throughput.pdf)

The controlled runs use the same request stream at every sweep point. The two-stage alternatives each optimize their order and feasible layer split by simulating all such splits on that stream. Experiments 1–3 reuse the prior capacity pilot's overloaded Poisson rates of 1.347 requests/s for CNN/DailyMail and 0.295 for Azure where applicable. Search wall times exclude building the shared problem and evaluating the chosen allocation. Completion time includes modeled allocation and switching delays.

[Results summary](results_summary.md) · Previous versions are preserved on the `archive/pre-cleanup-65820` branch.

## Supplemental checks

From the directory containing `simulator/`:

```sh
python -m simulator.experiments.extra_checks
python -m simulator.experiments.make_heatmap
```

The supplement writes 32 placement simulations and two surrogate checks to [extra_checks.jsonl](results/extra_checks.jsonl). Completed DP matched the exhaustive surrogate minimum of 0.060 s/request across 39 feasible placements. At 50 Mbit/s, the heuristic screened 145 orders and reached a local minimum over its immediate order neighborhood at 2.439712 s/request, compared with DP's 1.900992 s/request. The best of 43 feasible neighbors tied the heuristic, and budgets up to 6144 returned the same allocation and score.

Both algorithms used all eight GPUs at 0% and 99% congestion in the two additional layouts. At 50 Mbit/s, DP omitted Rack 0 for CNN/DailyMail in both layouts, and the heuristic's throughput was 42.8% lower than DP's in one layout. Both algorithms used all eight GPUs for Azure at every tested congestion level. The layout and request-stream seed vary together. [Detailed results](results_summary.md#supplemental-checks)

The plotting command uses the existing core results to render the [eight-panel paper heatmap](plots/core_selection_heatmap_paper.pdf). The [sixteen-panel heatmap](plots/core_selection_heatmap.pdf) includes the two baselines.
