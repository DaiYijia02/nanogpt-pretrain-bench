#!/usr/bin/env python3
"""Headless runner & structured trace recorder for Codex CLI on Modal Model APIs."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def check_connectivity(base_url: str, token: str) -> str:
    req = urllib.request.Request(
        f"{base_url}/v1/models",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            ids = [m.get("id", "") for m in body.get("data", [])]
            return f"HTTP {resp.status} ({len(ids)} models: {ids})"
    except Exception as exc:
        return f"ERR: {type(exc).__name__}: {exc}"


def write_summary(
    log_dir: Path,
    exit_code: int,
    elapsed: float,
    model: str,
    synth_model: str,
    region: str,
    connectivity: str,
) -> None:
    out_path = Path("/app/output/train.jsonl")
    summary: dict = {
        "agent": "codex-modal",
        "model": model,
        "synth_model": synth_model,
        "region": region,
        "connectivity": connectivity,
        "exit_code": exit_code,
        "elapsed_sec": round(elapsed, 2),
    }
    ws_files = []
    for p in sorted(Path("/app").rglob("*")):
        if p.is_file() and "/app/data/" not in str(p) and "/app/.agent_logs/" not in str(p):
            ws_files.append({"path": str(p), "bytes": p.stat().st_size})
    summary["workspace_files"] = ws_files[:100]

    trace_p = log_dir / "agent_trace.jsonl"
    stderr_p = log_dir / "agent_stderr.log"
    summary["trace_bytes"] = trace_p.stat().st_size if trace_p.is_file() else 0
    summary["trace_lines"] = sum(1 for _ in trace_p.open("rb")) if trace_p.is_file() else 0
    summary["stderr_bytes"] = stderr_p.stat().st_size if stderr_p.is_file() else 0

    if out_path.is_file():
        summary["train_jsonl_bytes"] = out_path.stat().st_size
        doc_chars = []
        for line in out_path.open("r", encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line).get("text", "")
                if isinstance(t, str) and t.strip():
                    doc_chars.append(len(t))
            except Exception:
                pass
        summary["train_jsonl_docs"] = len(doc_chars)
        summary["train_jsonl_total_chars"] = sum(doc_chars)
        if doc_chars:
            summary["doc_chars_min"] = min(doc_chars)
            summary["doc_chars_median"] = int(statistics.median(doc_chars))
            summary["doc_chars_max"] = max(doc_chars)

    (log_dir / "agent_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[runner] Summary:\n" + json.dumps(summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--synth-model", required=True)
    parser.add_argument("--region", default="us-west")
    args = parser.parse_args()

    log_dir = Path("/tmp/valkyrie/.agent_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("agent_trace.jsonl", "agent_stderr.log", "agent_summary.json"):
        (log_dir / fname).touch()

    token = os.environ.get("MODAL_PROXY_TOKEN", "").strip()
    if not token:
        print("[runner] ERROR: MODAL_PROXY_TOKEN is not set in environment!", flush=True)
        return 1

    base_url = f"https://inference.{args.region}.modal.direct"
    conn = check_connectivity(base_url, token)
    print(f"[runner] codex-modal | model={args.model} | synth={args.synth_model} | {conn}", flush=True)

    codex_dir = Path.home() / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    (codex_dir / "config.toml").write_text(
        '[model_providers.modal]\n'
        'name = "Modal"\n'
        f'base_url = "{base_url}/v1"\n'
        'env_key = "MODAL_PROXY_TOKEN"\n'
        'wire_api = "responses"\n'
        'request_max_retries = 12\n'
        'stream_max_retries = 10\n'
        'stream_idle_timeout_ms = 300000\n',
        encoding="utf-8",
    )

    prompt = Path(args.problem).read_text(encoding="utf-8")
    env = os.environ.copy()
    env["SYNTH_API_BASE_URL"] = f"{base_url}/v1"
    env["SYNTH_MODEL"] = args.synth_model
    env["SYNTH_API_KEY"] = token

    cmd = [
        "codex",
        "exec",
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--model",
        args.model,
        "--config",
        'model_provider="modal"',
        prompt,
    ]
    print(f"[runner] Executing: codex exec --json --model {args.model} <{len(prompt)} chars> ...", flush=True)

    t0 = time.time()
    trace_path = log_dir / "agent_trace.jsonl"
    stderr_path = log_dir / "agent_stderr.log"

    with trace_path.open("w", encoding="utf-8") as tf, stderr_path.open("w", encoding="utf-8") as ef:
        proc = subprocess.Popen(
            cmd,
            cwd="/app",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=ef,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        event_count = 0
        for line in proc.stdout:
            tf.write(line)
            tf.flush()
            event_count += 1
            if event_count <= 5 or event_count % 25 == 0:
                print(f"[codex event #{event_count}] {line.strip()[:220]}", flush=True)
        exit_code = proc.wait()

    elapsed = time.time() - t0
    if exit_code != 0:
        err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        print(f"[runner] codex exited with {exit_code}. stderr tail:\n{err_tail}", flush=True)
        if trace_path.is_file():
            tail_lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
            print("[runner] trace tail:\n" + "\n".join(l[:600] for l in tail_lines), flush=True)

    write_summary(log_dir, exit_code, elapsed, args.model, args.synth_model, args.region, conn)
    if exit_code != 0 and Path("/app/output/train.jsonl").is_file() and Path("/app/output/train.jsonl").stat().st_size > 1000:
        print("[runner] /app/output/train.jsonl exists; returning 0 so verifier grades it and artifacts upload.", flush=True)
        return 0
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
