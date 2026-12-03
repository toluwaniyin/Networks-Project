# Calibration and held-out validation

## GPU observations

`gpu_profiles.csv` contains the positive-token rows from the single-GPU Llama-2-70B tables in the Helix artifact at revision `8639497a4aaf1eb3b7594614cb0bbd376c1342b3`. The A100 40 GB, L4 24 GB, and T4 16 GB tables are kept as separate prefill and decode curves. The Helix loader identifies the time unit as milliseconds, and the model wrappers interpret the values as per-layer durations. This copy converts timing to seconds, excludes the zero-token sentinel, and reserves every fifth interior observation starting with the third positive point for holdout. The original precision, separate prefill batch and prompt dimensions, and decode cache lengths are unspecified in the imported CSVs. [Pinned Helix tables and wrappers](https://github.com/Thesys-lab/Helix-ASPLOS25/tree/8639497a4aaf1eb3b7594614cb0bbd376c1342b3/simulator/model_manager/llama2_70b) · [Helix CSV reader](https://github.com/Thesys-lab/Helix-ASPLOS25/blob/8639497a4aaf1eb3b7594614cb0bbd376c1342b3/simulator/event_simulator/utils.py) · [Helix license](HELIX-LICENSE.txt)

The Helix adapter queries prefill with `batch_size * prompt_length` total input tokens and queries decode with `batch_size` new tokens. Cached context has no effect on this decode curve. Scaling by layer count assumes homogeneous layers. Interpolation errors measure how well the adapter recovers unseen token counts in those tables. A low error on that task does not establish accuracy for unseen cache lengths, execution precisions, or end-to-end serving.

HexGen evaluates Llama-2-70B across heterogeneous deployments using combinations of pipeline and tensor parallelism. The published serving results and artifact benchmark entry points do not provide a matched set of isolated single-GPU layer observations with batch size, context, and precision for this simulator. [HexGen paper](https://proceedings.mlr.press/v235/jiang24f.html) · [HexGen benchmark artifact](https://github.com/Relaxed-System-Lab/HexGen/tree/main/benchmark)

Sarathi-Serve released real operation timing CSVs for Figure 2. Those measurements use Yi-34B with two A100 80 GB PCIe GPUs and two-way tensor parallelism over NVLink. The totals include communication and use a different model and execution setup. Dividing those times by layer count would still describe the two-GPU configuration. [Sarathi-Serve paper](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [Figure 2 data and method](https://github.com/microsoft/sarathi-serve/tree/osdi-sarathi-serve/osdi-experiments/figure-2)

Useful additional data would be single-GPU forward-pass timings for the same model, precision and inference backend at several combinations of batch size and prompt or cached context length, with known timed layer count. An end-to-end check also needs a matching directed topology, layer placement, workload and serving policy, plus measured throughput and request latencies.

## GPU CSV schema

| Field | Meaning |
| --- | --- |
| `gpu_type`, `model`, `precision` | Hardware, model and effective precision. Use `unspecified` when the source does not report precision. |
| `phase` | `prefill` or `decode` |
| `batch_size`, `context_length` | Request count and context including the input token. Both are required for a batch/context profile. |
| `aggregate_tokens` | Alternative token-only axis for sources such as Helix. Leave batch size and context blank for these rows. |
| `layer_count`, `execution_time_seconds` | Number of layers timed and duration of one forward pass |
| `split`, `source` | `fit` or `holdout`, plus a source URL or measurement record |

Fit rows for batch/context profiles must form a complete grid for each hardware, model, precision and phase. Holdout coordinates should be excluded from the fit. Holding out an entire interior batch size or context length preserves the grid.

## Network observations

`network_profiles.csv` contains selected GPU-to-GPU transfer latency measurements from section 3 of Oracle's OSU CUDA-aware MPI benchmark on H100 RDMA nodes. The CSV stores the profile ID, payload bytes, transfer seconds, split and source. The model fits `seconds = fixed_seconds + payload_bytes * slope` using the 1-byte and 524,288-byte anchors. The fit yields **151.58 Gbit/s** effective bandwidth and **32.68 µs** fixed latency, including stack and device overhead. The other ten payload sizes are held out. This is a transfer model fit on one published system. It has no measured basis for reverse-direction differences or for payloads beyond the fitted size range. [Oracle GPU-to-GPU RDMA measurements](https://blogs.oracle.com/cloud-infrastructure/zettascale-osu-nccl-benchmark-h100-ai-workloads)

## Reproduce validation

From the directory containing the `simulator/` package:

```bash
python3 -m simulator.calibration.validate --output simulator/calibration/validation_results.csv
```

[The results CSV](validation_results.csv) gives each held-out measurement, prediction, absolute error in seconds, absolute relative error in percent, and whether the held-out coordinate was outside the fit range. The CLI reports mean absolute error and mean absolute percentage error per profile.

| Held-out GPU curve | Points | Mean absolute error (ms per layer) | Mean absolute percentage error |
| --- | ---: | ---: | ---: |
| A100 prefill | 9 | 0.444 | 3.13% |
| A100 decode | 12 | 0.142 | 3.86% |
| L4 prefill | 6 | 1.083 | 1.71% |
| L4 decode | 9 | 0.494 | 3.59% |
| T4 prefill | 6 | 5.167 | 3.03% |
| T4 decode | 9 | 0.828 | 4.52% |

Across ten held-out network payloads, mean absolute error is **1.05 µs** and mean absolute percentage error is **2.58%**. Both sets of holdouts are within-source comparisons.

## Example using calibrated resources

`calibrated_llama2_70b.json` defines a hypothetical A100/L4 pipeline. It combines Helix compute curves with an H100 cluster's fitted link parameters as a network assumption. Memory accounting uses an approximate 70 billion parameters, two bytes per weight, activation and KV element, decimal capacity labels, and a 1 GB runtime reserve per GPU. The modeled prefill payload exceeds the network's largest measured payload, so its link cost extrapolates the linear fit. The existing synthetic scenarios remain separate.

```python
from simulator.calibration.data import load_calibrated_topology
from simulator.config import Allocation, load_workload
from simulator.pipeline import simulate_pipeline

scenario = "simulator/calibration/calibrated_llama2_70b.json"
topology = load_calibrated_topology(scenario)
model, workload = load_workload(scenario)
allocation = Allocation(tuple(gpu.id for gpu in topology.gpus), (12,) * 6 + (4, 4))
print(simulate_pipeline(allocation, topology, model, workload).output_tokens_per_second)
```

## Optional Colab profiler

In Colab, enable a CUDA GPU runtime and open the project from the directory containing `simulator/`. Use PyTorch from the GPU runtime and install the optional Transformers version separately. The script initializes a small random Llama model, so it needs no checkpoints or tokenizer downloads.

```bash
python3 -m pip install transformers==4.51.3
python3 -m simulator.calibration.profile_colab --output local_gpu_profiles.csv
python3 -m simulator.calibration.validate --gpu local_gpu_profiles.csv
```

The profiler measures FP16 CUDA event time for the model body, including embeddings and final normalization. It measures one cached decode step after constructing the prior cache outside the timed interval, and records the median over repeated passes. Results describe the local GPU, the configured random model, and its attention backend. The default run fits at 128 and 512 tokens and holds out context 256. The CUDA timing path has not been run for this project. [Transformers Llama API](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/llama)
