# MIT 6.5820 · Topology-aware LLM placement

This discrete-event simulator places an 80-layer Llama-2-70B pipeline on heterogeneous GPUs in a Clos fabric. A transfer reserves all directed physical links on its route at the path's residual bottleneck rate. Pipeline boundaries can therefore contend for shared links.

The measurement-based experiments sample paired CNN/DailyMail and Azure request lengths. Depending on the experiment, requests start in a backlog or arrive as a seeded Poisson stream. Fixed microbatches of 1, 2, 4 or 8 pack prompts and release completed sequences during autoregressive decoding. Compute estimates use matched FP16 Vidur operator profiles for A100 and H100, with Helix profiles for L4, T4 and V100. [Workload provenance](results/clos_workloads.json) · [Timing provenance and limitations](calibration/sources.md)

The bounded heuristic supports the original stage-and-boundary objective and an optional objective that also counts aggregate directed physical-link demand. Dynamic programming solves the original surrogate exactly when it completes. The final experiments compare network provisioning, batch sizes, placements across five GPU layouts crossed with five request streams, and heuristic-only, DP-only, original hybrid and drain-aware hybrid deployment.

The historical baseline uses batch one and Helix-based timings, including a scaled A100 proxy for H100. Its runner, raw results and diagnostic checks remain available. [Baseline and final findings](results_summary.md)

## Project structure

| Location | Contents |
|---|---|
| `topology.py`, `simulator.py`, `workloads.py` | Clos routing, event scheduling and request sampling |
| `allocator.py`, `costs.py`, `profiles.py`, `config.py` | Placement objectives, search, memory and timing |
| `calibration/` | Timing data, pinned sources, licenses and extraction |
| `experiments/run.py`, `experiments/scenarios.py` | Final experiments, shared layouts and workload loading |
| `experiments/baseline.py`, `experiments/validation.py` | Historical experiments and diagnostic checks |
| `experiments/plot.py`, `experiments/archive/` | Final figure renderer and historical visualization commands |
| `results/`, `plots/`, `tests/` | Raw data, figures and correctness tests |

## Reproduce the final paper

Run from the directory containing `simulator/`. The commands were verified with Python 3.12. The repository-root `requirements.txt` lists NumPy, Matplotlib and pytest.

```sh
python -m pip install -r requirements.txt
python -m pytest -q simulator/tests

# Render the six final PDFs from the committed results into a fresh directory.
figure_dir=$(mktemp -d)
python -m simulator.experiments.plot --output "$figure_dir"

# Recompute the measurement-based results, then render figures from that run.
run_dir=$(mktemp -d)
for section in profiles pilot network network-tail communication optimum robust job; do
  python -m simulator.experiments.run "$section" --output "$run_dir" || exit
done
python -m simulator.experiments.plot --results "$run_dir" --output "$run_dir/plots"
```

The full sweeps take longer than a smoke test. For a quick check, run the `profiles` and `optimum` sections or use `job --stress-only`, with `--output` pointing to a fresh directory. Search timings and timeout incumbents can vary by host.

The six paper PDFs are the [Clos topology](plots/core_topology.pdf), [profile validation](plots/validity_profiles.pdf), [network provisioning](plots/validity_network.pdf), [robustness](plots/validity_robustness.pdf), [physical-link objective](plots/validity_physical.pdf) and [hybrid jobs](plots/validity_jobs.pdf).

## Reproduce the historical baseline

```sh
baseline_dir=$(mktemp -d)
python -m simulator.experiments.baseline --output "$baseline_dir"
python -m simulator.experiments.baseline --only hybrid-stress --output "$baseline_dir"
python -m simulator.experiments.validation --output "$baseline_dir"
python -m simulator.experiments.archive.plot --output "$baseline_dir/plots"
python -m simulator.experiments.archive.make_heatmap --output "$baseline_dir/plots"
```

The archived plot commands read the committed baseline results. Historical figures are in [plots/baseline](plots/baseline). The Git branch `archive/final-measurement-before-audit` also preserves the full pre-audit state and module names.

The committed workload pairs are sufficient for every experiment above. To rebuild them from the original local inputs, install the optional `pyarrow==20.0.0` and `tiktoken==0.9.0` dependencies and run `python -m simulator.experiments.prepare_workloads --help` for the required files. [Workload preparation](experiments/prepare_workloads.py)
