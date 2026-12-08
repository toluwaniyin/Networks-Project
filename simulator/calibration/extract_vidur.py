"""Archive the original compatible Vidur CSV rows from a pinned checkout."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

COMMIT = "abae7f63aa857300f5cdc6f5e0d27860cd24721b"
DESTINATION = Path(__file__).with_name("vidur")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    commit = subprocess.check_output(
        ["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected Vidur {COMMIT}")
    DESTINATION.mkdir(exist_ok=True)
    (DESTINATION / "LICENSE").write_bytes((args.checkout / "LICENSE").read_bytes())
    manifest = {}
    for device in ("a100", "h100"):
        for operator in ("mlp", "attention"):
            path = f"data/profiling/compute/{device}/meta-llama/Llama-2-70b-hf/{operator}.csv"
            original = (args.checkout / path).read_bytes()
            reader = csv.DictReader(io.StringIO(original.decode()))
            output = io.StringIO()
            writer = csv.DictWriter(output, reader.fieldnames)
            writer.writeheader()
            count = 0
            for row in reader:
                if row["num_tensor_parallel_workers"] != "1":
                    continue
                if operator == "attention":
                    if row["is_prefill"] == "True" and row["kv_cache_size"] != "0":
                        continue
                    if int(row["batch_size"]) > 8:
                        continue
                writer.writerow(row)
                count += 1
            destination = DESTINATION / f"{device}_{operator}.csv.gz"
            destination.write_bytes(gzip.compress(output.getvalue().encode(), mtime=0))
            manifest[destination.name] = dict(path=path, rows=count,
                upstream_sha256=hashlib.sha256(original).hexdigest(),
                archive_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (DESTINATION / "manifest.json").write_text(json.dumps(
        dict(commit=commit, files=manifest), indent=2) + "\n")


if __name__ == "__main__":
    main()
