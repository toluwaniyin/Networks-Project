"""Optionally profile a small random Llama model on a Colab CUDA runtime."""

import argparse
import csv
from pathlib import Path
from statistics import median

from .data import GPU_FIELDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--holdout-contexts", type=int, nargs="+", default=[256])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    batches, contexts = sorted(set(args.batch_sizes)), sorted(set(args.contexts))
    holdout = set(args.holdout_contexts)
    if min(batches) < 1 or not 2 <= min(contexts) <= max(contexts) <= 4096:
        parser.error("Batch sizes must be positive and contexts must be between 2 and 4096")
    if not holdout < set(contexts):
        parser.error("Holdout contexts must be a proper subset of contexts")
    if args.layers < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("Layers and repetitions must be positive and warmup must be nonnegative")

    try:
        import torch
        import transformers
        from transformers import LlamaConfig, LlamaModel
    except ImportError:
        parser.error("Install CUDA-enabled PyTorch and transformers==4.51.3 in the optional GPU environment")
    if not torch.cuda.is_available():
        parser.error("Select a CUDA GPU runtime in Colab")

    torch.manual_seed(1729)
    config = LlamaConfig(
        vocab_size=4096,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=args.layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=4096,
    )
    model = LlamaModel(config).eval().to(device="cuda", dtype=torch.float16)
    model_name = "random-llama-h512-ff1536-q8-kv4-v4096"
    source = (
        f"Local CUDA events, torch {torch.__version__}, CUDA {torch.version.cuda}, "
        f"transformers {transformers.__version__}, {config._attn_implementation} attention, "
        f"median of {args.repeats}, warmup {args.warmup}, seed 1729"
    )
    gpu = torch.cuda.get_device_name()
    measurements = []
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for batch in batches:
            for context in contexts:
                tokens = torch.randint(config.vocab_size, (batch, context), device="cuda")
                next_token = tokens[:, -1:].contiguous()
                for phase in ("prefill", "decode"):
                    samples = []
                    for repeat in range(args.warmup + args.repeats):
                        if phase == "decode":
                            cache = model(tokens[:, :-1], use_cache=True).past_key_values
                            start.record()
                            model(next_token, past_key_values=cache, use_cache=True)
                        else:
                            start.record()
                            model(tokens, use_cache=True)
                        stop.record()
                        stop.synchronize()
                        if repeat >= args.warmup:
                            samples.append(start.elapsed_time(stop) / 1_000)

                    split = "holdout" if context in holdout else "fit"
                    measurements.append((
                        gpu, model_name, "float16", phase, batch, context, "",
                        args.layers, median(samples), split, source,
                    ))
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(GPU_FIELDS)
        writer.writerows(measurements)


if __name__ == "__main__":
    main()
