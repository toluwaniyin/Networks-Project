"""Extract reproducible paired lengths from local CNN/DailyMail and Azure files."""

import argparse
import base64
from itertools import islice
from unittest.mock import patch
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CNN_URL = "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet"
AZURE_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
INSTRUCTION = "Summarize the following article:\n\n"
ENCODING_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def cnn_pairs(path, vocabulary):
    import pyarrow.parquet as pq
    import tiktoken
    import tiktoken_ext.openai_public as public

    # Use tiktoken's published configuration with a verified local vocabulary.
    def local_ranks(url, expected_hash):
        contents = vocabulary.read_bytes()
        if url != ENCODING_URL or hashlib.sha256(contents).hexdigest() != expected_hash:
            raise ValueError("Tokenizer vocabulary does not match cl100k_base")
        return {base64.b64decode(token): int(rank)
                for token, rank in (line.split() for line in contents.splitlines())}

    with patch.object(public, "load_tiktoken_bpe", local_ranks):
        encoding = tiktoken.Encoding(**public.cl100k_base())
    table = pq.read_table(path, columns=["article", "highlights"])
    for index, row in enumerate(table.to_pylist()):
        article, summary = row["article"].strip(), row["highlights"].strip()
        if article and summary:
            yield index, len(encoding.encode_ordinary(INSTRUCTION + article)), len(encoding.encode_ordinary(summary))


def azure_pairs(path, row_limit):
    with path.open(newline="", encoding="utf-8-sig") as file:
        for index, row in enumerate(csv.DictReader(file)):
            if index == row_limit:
                break
            try:
                p, g = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            except (TypeError, ValueError):
                continue  # Includes a trailing incomplete line in a byte prefix.
            if 0 < p <= 512 and g >= 256 and g >= 2 * p and p + g <= 4096:
                yield index, p, g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--conv", type=Path, required=True)
    parser.add_argument("--azure-row-limit", type=int, default=2_000_000)
    parser.add_argument("--output", type=Path, default=Path(__file__).parents[1] / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = {"cnn": 5820, "code": 5821, "conv": 5822}
    sources = {
        "cnn": [r for r in cnn_pairs(args.cnn, args.vocabulary) if r[1] + r[2] <= 4096],
        "code": list(azure_pairs(args.code, args.azure_row_limit)),
        "conv": list(azure_pairs(args.conv, args.azure_row_limit)),
    }
    metadata = {"azure_row_limit": args.azure_row_limit, "context_limit": 4096,
                "seed": seeds, "eligible": {k: len(v) for k, v in sources.items()}, "stats": {}}
    for workload, labels in (("summarization", ("cnn",)), ("decode", ("code", "conv"))):
        pairs = []
        with (args.output / f"clos_{workload}_pairs.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("source", "source_row", "prompt", "output"))
            for label in labels:
                rows = sources[label]
                n = min(len(rows), 1500 if label == "cnn" else 750)
                if not n:
                    raise ValueError(f"No valid rows in {label}")
                indices = np.random.default_rng(seeds[label]).choice(len(rows), n, replace=False)
                for index in sorted(indices):
                    row = rows[index]
                    writer.writerow((label, *row))
                    pairs.append(row[1:])
        def stats(values):
            return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                        p95=float(np.percentile(values, 95)), maximum=int(max(values)))
        metadata["stats"][workload] = dict(n=len(pairs), prompt=stats([p for p, _ in pairs]),
                                           output=stats([g for _, g in pairs]))
    def prefix_hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as file:
            lines = 0
            for line in islice(file, args.azure_row_limit + 1):
                digest.update(line)
                lines += 1
        if lines != args.azure_row_limit + 1:
            raise ValueError(f"{path} has fewer than the requested Azure prefix rows")
        return digest.hexdigest()

    metadata.update(
        cnn_sha256=hashlib.sha256(args.cnn.read_bytes()).hexdigest(),
        cnn_source=CNN_URL,
        cnn_instruction=INSTRUCTION,
        tokenizer="tiktoken 0.9.0 cl100k_base",
        vocabulary_sha256=hashlib.sha256(args.vocabulary.read_bytes()).hexdigest(),
        azure_sources={k: AZURE_URL + f"AzureLLMInferenceTrace_{k}_1week.csv" for k in ("code", "conv")},
        azure_prefix_sha256={k: prefix_hash(getattr(args, k)) for k in ("code", "conv")},
        azure_filter="0 < ContextTokens <= 512; GeneratedTokens >= 256 and >= 2*ContextTokens; sum <= 4096",
    )
    (args.output / "clos_workloads.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
