#!/usr/bin/env python3
"""Live dashboard & log viewer for the 4 nanoGPT pretraining benchmark runs.

Usage:
    python3 watch_runs.py                     # Live refreshing dashboard (every 10s)
    python3 watch_runs.py --once              # Print a single snapshot and exit
    python3 watch_runs.py --follow claude-glm # Stream full live logs for one run
    python3 watch_runs.py --tail 15           # Show last 15 meaningful log lines per run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "runs" / "manifest.json"
VALKYRIE_BIN = shutil.which("valkyrie") or str(Path.home() / ".local" / "bin" / "valkyrie")


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def run_cmd(args: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            [VALKYRIE_BIN, *args],
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    except subprocess.TimeoutExpired:
        return 124, "(timed out querying valkyrie)"
    except Exception as exc:
        return 1, f"(error: {exc})"


def parse_status(show_text: str) -> dict:
    info = {"progress": "unknown", "started_at": "", "tasks": "", "error": ""}
    for line in show_text.splitlines():
        s = line.strip()
        if s.startswith("Progress"):
            info["progress"] = s.split(None, 1)[1].strip()
        elif s.startswith("Started at"):
            info["started_at"] = s.replace("Started at", "", 1).strip()
        elif s.startswith("Tasks"):
            info["tasks"] = s.split(None, 1)[1].strip()
        elif s.startswith("- 1/1 tasks:"):
            info["error"] = s
    return info


def extract_meaningful_lines(logs_text: str, tail: int) -> tuple[int, list[str], str]:
    lines = logs_text.splitlines()
    event_count = 0
    phase = "starting / installing"
    interesting: list[str] = []

    for line in lines:
        m = re.search(r"\[(claude|codex) event #(\d+)\]", line)
        if m:
            event_count = max(event_count, int(m.group(2)))
        if "Finished installing dependencies" in line:
            phase = "installed -> starting agent"
        elif "[runner] Executing" in line:
            phase = "agent running"
        elif "[verifier]" in line:
            phase = "GPU verifier training nanoGPT"
        elif "[runner] Summary:" in line:
            phase = "agent finished -> verifying"
        elif "[ERROR]" in line:
            phase = "ERROR"

        # Skip noisy apt-get unpacking / thinking_tokens delta lines
        if any(
            skip in line
            for skip in (
                "thinking_tokens",
                "Preparing to unpack",
                "Unpacking ",
                "Selecting previously unselected",
                "Reading database",
                "Get:",
                "Hit:",
                "Setting up ",
            )
        ):
            continue
        cleaned = re.sub(r"^\d{4}-\d{2}-\d{2}T(\d{2}:\d{2}:\d{2})\.\d+Z\s+\[[^\]]+\]\s*", r"\1 ", line).strip()
        if cleaned:
            interesting.append(cleaned)

    return event_count, interesting[-tail:], phase


def fetch_run_snapshot(entry: dict, tail: int) -> dict:
    run_id = entry["run_id"]
    _, show_out = run_cmd(["run", "show", run_id], timeout=25)
    _, logs_out = run_cmd(["run", "logs", run_id], timeout=30)
    status = parse_status(show_out)
    event_count, tail_lines, phase = extract_meaningful_lines(logs_out, tail=tail)
    return {
        **entry,
        **status,
        "event_count": event_count,
        "phase": phase,
        "tail_lines": tail_lines,
    }


def render_dashboard(snapshots: list[dict], clear: bool = False) -> None:
    if clear:
        sys.stdout.write("\033[2J\033[H")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== nanoGPT Pretraining Benchmark Monitor ({now}) ===")
    print("Dataset: nanogpt-pretrain/edu-pretrain@v5 (10M training tokens, 30 min agent timeout)\n")

    header = f"{'LABEL':<16} {'AGENT':<12} {'PROGRESS':<26} {'PHASE':<28} {'EVENTS':>7}  {'RUN ID'}"
    print(header)
    print("-" * len(header))
    for s in snapshots:
        print(
            f"{s['label']:<16} {s['agent']:<12} {s['progress'][:25]:<26} "
            f"{s['phase'][:27]:<28} {s['event_count']:>7}  {s['run_id']}"
        )

    for s in snapshots:
        print(f"\n--- {s['label']} ({s['main_model']} -> synth: {s['synth_model']}) | {s['run_id']} ---")
        if s["started_at"]:
            print(f"Started: {s['started_at']} | Status: {s['progress']} | Phase: {s['phase']}")
        if s["error"]:
            print(f"ERROR: {s['error']}")
        if not s["tail_lines"]:
            print("  (no logs yet)")
        else:
            for line in s["tail_lines"]:
                print("  " + line[:150])
    print("", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live log viewer for the 4 benchmark runs.")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit.")
    parser.add_argument("--interval", type=int, default=12, help="Refresh interval in seconds (default: 12).")
    parser.add_argument("--tail", type=int, default=8, help="Meaningful log lines to show per run (default: 8).")
    parser.add_argument(
        "--follow",
        type=str,
        default=None,
        help="Stream live logs for one run label (claude-deepseek, claude-glm, codex-deepseek, codex-glm).",
    )
    args = parser.parse_args()

    manifest = load_manifest()
    runs = manifest["runs"]

    if args.follow:
        match = next((r for r in runs if r["label"] == args.follow or r["run_id"] == args.follow), None)
        if not match:
            labels = ", ".join(r["label"] for r in runs)
            raise SystemExit(f"Unknown run '{args.follow}'. Available: {labels}")
        print(f"Following live logs for {match['label']} ({match['run_id']})... (Ctrl+C to stop)\n", flush=True)
        os.execv(VALKYRIE_BIN, [VALKYRIE_BIN, "run", "logs", match["run_id"], "--follow"])

    while True:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, len(runs))) as ex:
            snapshots = list(ex.map(lambda r: fetch_run_snapshot(r, args.tail), runs))
        render_dashboard(snapshots, clear=(not args.once and sys.stdout.isatty()))
        if args.once:
            break
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
