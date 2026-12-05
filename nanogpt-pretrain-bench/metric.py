# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Dataset-level Harbor/Valkyrie metric script for nanogpt-pretrain-bench.

Reads per-trial reward maps from a JSONL file (-i) and writes aggregated mean
metrics to a JSON file (-o). Handles null trials gracefully and guarantees
finite numeric outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def main(input_path: Path, output_path: Path) -> None:
    buckets: dict[str, list[float]] = defaultdict(list)
    total_trials = 0
    valid_trials = 0

    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        total_trials += 1
        record = json.loads(line)
        if not isinstance(record, dict):
            continue
        valid_trials += 1
        for key, value in record.items():
            if is_finite_number(value):
                buckets[str(key)].append(float(value))

    metrics: dict[str, float] = {}
    for key in sorted(buckets):
        vals = buckets[key]
        if vals:
            metrics[key] = round(sum(vals) / len(vals), 6)

    if not metrics:
        metrics["reward"] = -12.0

    metrics["valid_trial_rate"] = round(valid_trials / total_trials, 6) if total_trials > 0 else 0.0
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate nanoGPT pretraining benchmark rewards.")
    parser.add_argument("-i", "--input-path", type=Path, required=True)
    parser.add_argument("-o", "--output-path", type=Path, required=True)
    args = parser.parse_args()
    main(args.input_path, args.output_path)
