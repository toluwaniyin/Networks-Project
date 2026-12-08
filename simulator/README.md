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

The runner checkpoints one scenario at a time in `results/core_results.jsonl`. Use a single writer. Use `--only 1` through `--only 4` to run a subset, `--switch-cost SECONDS` for job sensitivity, and `--output DIR` for a fresh checkpoint. The six figures use the default checkpoint and a 1 s switching delay. The 10,000-request decode job is CPU-intensive.

| Experiment | What changes |
|---|---|
| 1. Identical GPUs | An H100 anchor chooses a nearby or remote H100. Sweep remote uplink load with clear and congested local access. |
| 2. Mixed GPUs | Replace the nearby GPU with an A100. Sweep the remote residual bandwidth from 100 Gbit/s to 1 Mbit/s with both empirical workloads. |
| 3. Allocation cost | Use 4–64 scattered GPUs, three seeds, both workloads, and random, compute-only and network-only baselines. DP has a 2 s budget through 12 candidates, a 250 ms budget at 16, and is skipped at 32 and 64. |
| 4. Short and long jobs | Compare three policies on 10–10,000 requests. Queue the first eight at submission and use Poisson arrivals for the rest. |

## Model and code

- [topology.py](topology.py) builds eight-GPU racks and two spines. Each unordered rack pair uses a fixed spine. Directed links retain `capacity × (1 − background utilization)`. A transfer reserves all links on its path for serialization at the slowest residual link rate, then adds propagation. This is a circuit approximation with shared physical contention.
- [simulator.py](simulator.py) schedules individual requests with up to eight active at once. Prefill emits the first token and each decode pass follows the preceding pass. The model reserves memory for weights, KV cache and a 2 GB GPU runtime reserve. GPU compute uses fixed Helix-derived proxies. H100 duration is A100 proxy duration divided by 2 for prefill and 1.5 for decode. Real device throughput can differ. [Calibration](calibration/sources.md)
- [allocator.py](allocator.py) scores placements by the largest mean full-request service on a GPU stage or logical pipeline boundary. The heuristic screens a bounded set of orders and balances layers. DP keeps the best boundary score per subset and final GPU and is exact for the surrogate if it finishes. Shared contention and queueing affect simulated throughput beyond that surrogate. The tests check DP against small exhaustive enumeration.
- [workloads.py](workloads.py) independently samples empirical pairs and seeded exponential interarrivals. The [workload table](results_summary.md) summarizes the CNN/DailyMail reference-length proxy and the Azure filtered pair pool. Counts and source hashes are in the [workload metadata](results/clos_workloads.json). The [preprocessing script](experiments/prepare_workloads.py) can regenerate the committed pairs from local source files with optional `pyarrow==20.0.0` and `tiktoken==0.9.0`. [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail) · [Azure trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) · [DynamoLLM](https://arxiv.org/abs/2408.00741)
- [experiments/paper.py](experiments/paper.py) runs the four comparisons. In experiment 4 the hybrid deploys after measured heuristic CPU time. A second event occurs after measured DP CPU time. The hybrid uses independent saturated pilot rates and estimates unadmitted work from the queue plus a population mean for future requests. It switches if `W / R_H > switch_cost + W / R_D`, after draining admitted requests and rechecking GPU availability. New arrivals queue during the drain and fixed delay. There is no KV migration or arrival forecasting.

The controlled runs use the same request stream at every sweep point. The two-stage alternatives each optimize their order and feasible layer split by simulating all such splits on that stream. Experiments 1–3 reuse the prior capacity pilot's overloaded Poisson rates of 1.347 requests/s for CNN/DailyMail and 0.295 for Azure where applicable. Search wall times exclude building the shared problem and evaluating the chosen allocation. Completion time includes modeled allocation and switching delays.

[Results summary](results_summary.md) · Previous versions are preserved on the `archive/pre-cleanup-65820` branch.
