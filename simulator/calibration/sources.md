# GPU timing data

`gpu_profiles.csv` retains the A100 40 GB Llama-2-70B per-layer measurements from the pinned Helix artifact. The table uses seconds and omits the zero-token row. The fit uses the original fit rows and excludes the reserved holdouts. Prefill indexes the curve by prompt tokens and decode by the number of new tokens. Cached context length does not affect the decode estimate. The single-request decode point extrapolates below the measured minimum of two. The artifact does not specify precision for these rows. [Helix profiles and wrappers](https://github.com/Thesys-lab/Helix-ASPLOS25/tree/8639497a4aaf1eb3b7594614cb0bbd376c1342b3/simulator/model_manager/llama2_70b) · [Helix license](HELIX-LICENSE.txt)

The A100 80 GB uses the A100 40 GB timing curve as a proxy. The H100 80 GB proxy divides those times by 2 for prefill and 1.5 for decode. These speedups are model assumptions. Both simulated devices have 80 decimal GB of memory with 2 GB reserved.
