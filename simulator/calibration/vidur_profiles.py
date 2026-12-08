"""Load matched FP16 TP1 Vidur Llama-2-70B operator timings."""
import csv
import gzip
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import median

from ..profiles import ComputeProfile, OperatorComputeProfile, ProfilePoint

FILES = Path(__file__).with_name("vidur")
DENSE = ("input_layernorm", "attn_pre_proj", "attn_rope", "attn_post_proj",
         "post_attention_layernorm", "mlp_up_proj", "mlp_act", "mlp_down_proj", "add")


def _seconds(row, operators):
    return sum(float(row[f"time_stats.{op}.median"] or 0) for op in operators) / 1000


@cache
def measurements(device):
    cells = {kind: defaultdict(list) for kind in ("dense", "prefill", "decode")}
    with gzip.open(FILES / f"{device.lower()}_mlp.csv.gz", "rt", newline="") as file:
        for row in csv.DictReader(file):
            cells["dense"][1, int(row["num_tokens"])].append(_seconds(row, DENSE))
    with gzip.open(FILES / f"{device.lower()}_attention.csv.gz", "rt", newline="") as file:
        for row in csv.DictReader(file):
            prefill = row["is_prefill"] == "True"
            phase = "prefill" if prefill else "decode"
            context = int(row["prefill_chunk_size" if prefill else "kv_cache_size"])
            ops = ("attn_input_reshape", "attn_output_reshape", f"attn_{phase}")
            cells[phase][int(row["batch_size"]), context].append(_seconds(row, ops))
    return {kind: tuple(ProfilePoint(batch, context, 1, median(times))
                        for (batch, context), times in sorted(grid.items()))
            for kind, grid in cells.items()}


@cache
def vidur_profiles(device):
    curves = {kind: ComputeProfile(f"Vidur {device} FP16 TP1 {kind}", points)
              for kind, points in measurements(device).items()}
    return tuple(OperatorComputeProfile(phase, curves["dense"], curves[phase])
                 for phase in ("prefill", "decode"))


def validation_points():
    """Hold out every fourth interior axis point, with endpoints retained."""
    for device in ("A100", "H100"):
        for kind, points in measurements(device).items():
            contexts = sorted({point.context_length for point in points})
            held_contexts = set(contexts[2:-1:4])
            # Check axis interpolation independently for contexts and batch sizes.
            axes = [("context", lambda p: p.context_length in held_contexts)]
            if kind == "decode":
                axes.append(("batch", lambda p: p.batch_size in (3, 6)))
            for axis, hold in axes:
                model = ComputeProfile(f"Vidur {device} validation",
                                       tuple(p for p in points if not hold(p)))
                for point in points:
                    if hold(point):
                        predicted = model.estimate(point.batch_size, point.context_length, 1)
                        yield dict(device=device, operator=kind, axis=axis, batch=point.batch_size,
                                   context=point.context_length, measured_s=point.execution_time_seconds,
                                   predicted_s=predicted.seconds, extrapolated=predicted.extrapolated)
