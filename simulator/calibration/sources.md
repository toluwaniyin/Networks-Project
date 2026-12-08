# GPU timing data

`gpu_profiles.csv` contains Llama-2-70B per-layer timings for A100 40 GB, L4, T4 and V100 from the pinned Helix artifact. Rows use seconds and exclude the zero-token sentinel and held-out rows from fitting. Prefill indexes the curve by prompt tokens. Decode indexes by newly generated tokens and does not account for KV-cache context length. Single-request decode extrapolates below the measured minimum of two. The CSVs do not specify execution precision, so this is a comparison of timing curves from a common artifact, with limited hardware comparability. [Helix timing tables and wrappers](https://github.com/Thesys-lab/Helix-ASPLOS25/tree/8639497a4aaf1eb3b7594614cb0bbd376c1342b3/simulator/model_manager/llama2_70b) · [Helix paper](https://www.cs.cmu.edu/~rvinayak/papers/Helix_ASPLOS_2025_Serving_LLMs_over_Heterogeneous_GPUs_and_Network_via_Max_Flow.pdf) · [Helix license](HELIX-LICENSE.txt)

| Simulated GPU | Memory (GB) | Timing used |
|---|---:|---|
| H100 | 80 | A100 curve scaled by the existing 2× prefill and 1.5× decode assumptions |
| A100 | 80 | A100 40 GB Helix measurements used as an 80 GB proxy |
| L4 | 24 | L4 Helix curve |
| T4 | 16 | T4 Helix curve |
| V100 | 16 | V100 Helix curve assigned to the 16 GB SKU |

Capacities use vendor nameplate GB in the simulator's existing decimal convention and a 2 GB reserve per device. The unchanged model accounts for two bytes per weight, activation, and KV element. Interpret that layout as FP16-compatible on the mixed cluster, since T4 and V100 lack native BF16 tensor support. The simulator models timing and memory only, so numerical accuracy and measured FP16 performance on these specific boards are outside the comparison. H200 and L40S were considered and omitted because the pinned artifact supplies no comparable single-device per-layer curves for them. [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100](https://www.nvidia.com/en-us/data-center/h100/) · [L4](https://www.nvidia.com/en-us/data-center/l4/) · [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [V100](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) · [CUDA precision support](https://docs.nvidia.com/cuda/archive/11.2.2/cuda-c-programming-guide/index.html)
