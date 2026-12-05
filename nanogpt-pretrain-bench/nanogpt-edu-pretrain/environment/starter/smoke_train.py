#!/usr/bin/env python3
"""Local development helper for validating /app/output/train.jsonl and evaluating on dev_sample.jsonl.

Usage:
    python3 /app/starter/smoke_train.py --train /app/output/train.jsonl --max-iters 150
    python3 /app/starter/smoke_train.py --train /app/output/train.jsonl --validate-only
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch

from nanogpt_model import GPT, GPTConfig, TRAIN_CONFIG


def tokenize_jsonl(path: Path, enc: tiktoken.Encoding) -> tuple[np.ndarray, int, int]:
    tokens: list[int] = []
    n_docs = 0
    total_bytes = 0
    eot = TRAIN_CONFIG["eot_token"]
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get("text"), str):
                raise ValueError(f"{path}:{line_no}: expected JSON object with string 'text'")
            text = rec["text"].strip()
            if not text:
                continue
            n_docs += 1
            total_bytes += len(text.encode("utf-8"))
            tokens.extend(enc.encode_ordinary(text))
            tokens.append(eot)
    return np.array(tokens, dtype=np.uint16), n_docs, total_bytes


def get_lr(it: int, max_iters: int) -> float:
    lr = TRAIN_CONFIG["learning_rate"]
    min_lr = TRAIN_CONFIG["min_lr"]
    warmup = min(TRAIN_CONFIG["warmup_iters"], max(1, max_iters // 10))
    if it < warmup:
        return lr * (it + 1) / warmup
    if it >= max_iters:
        return min_lr
    decay_ratio = (it - warmup) / max(1, max_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


@torch.no_grad()
def evaluate_full(
    model: GPT,
    val_tokens: np.ndarray,
    block_size: int,
    batch_size: int,
    device: str,
    amp_ctx,
) -> float:
    model.eval()
    n_blocks = (len(val_tokens) - 1) // block_size
    if n_blocks < 1:
        raise ValueError("Validation token stream shorter than block_size + 1")
    total_loss = 0.0
    total_count = 0
    for start in range(0, n_blocks, batch_size):
        end = min(start + batch_size, n_blocks)
        xs = np.stack([val_tokens[i * block_size : (i + 1) * block_size] for i in range(start, end)])
        ys = np.stack([val_tokens[i * block_size + 1 : (i + 1) * block_size + 1] for i in range(start, end)])
        x = torch.from_numpy(xs.astype(np.int64)).to(device)
        y = torch.from_numpy(ys.astype(np.int64)).to(device)
        with amp_ctx:
            _, loss = model(x, y)
        bs = end - start
        total_loss += float(loss.item()) * bs
        total_count += bs
    model.train()
    return total_loss / total_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("/app/output/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("/app/data/dev_sample.jsonl"))
    parser.add_argument("--max-iters", type=int, default=TRAIN_CONFIG["max_iters"])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if not args.train.is_file():
        raise SystemExit(f"Missing train file: {args.train}")
    size_bytes = args.train.stat().st_size
    if size_bytes > TRAIN_CONFIG["max_file_bytes"]:
        raise SystemExit(
            f"File too large: {size_bytes:,} bytes > limit {TRAIN_CONFIG['max_file_bytes']:,}"
        )

    enc = tiktoken.get_encoding(TRAIN_CONFIG["tokenizer"])
    train_tokens, n_docs, n_bytes = tokenize_jsonl(args.train, enc)
    print(
        f"[validate] {args.train}: {n_docs:,} docs | {len(train_tokens):,} tokens | "
        f"{size_bytes / 1e6:.2f} MB ({n_bytes / 1e6:.2f} MB text)"
    )
    if len(train_tokens) < TRAIN_CONFIG["min_train_tokens"]:
        raise SystemExit(
            f"Too few tokens: {len(train_tokens):,} < min {TRAIN_CONFIG['min_train_tokens']:,}"
        )
    if len(train_tokens) > TRAIN_CONFIG["max_train_tokens"]:
        raise SystemExit(
            f"Too many tokens: {len(train_tokens):,} > max {TRAIN_CONFIG['max_train_tokens']:,}"
        )
    print("[validate] Format and budget checks PASSED.")
    if args.validate_only:
        return

    val_tokens, n_val_docs, n_val_bytes = tokenize_jsonl(args.val, enc)
    print(f"[dev] {args.val}: {n_val_docs:,} docs | {len(val_tokens):,} tokens")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device == "cuda"
        else contextlib.nullcontext()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    torch.manual_seed(TRAIN_CONFIG["seed"])
    if device == "cuda":
        torch.cuda.manual_seed(TRAIN_CONFIG["seed"])
    rng = np.random.default_rng(TRAIN_CONFIG["seed"])

    cfg = GPTConfig()
    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizers(
        TRAIN_CONFIG["weight_decay"],
        TRAIN_CONFIG["learning_rate"],
        (TRAIN_CONFIG["beta1"], TRAIN_CONFIG["beta2"]),
        device,
    )
    print(f"[train] device={device} dtype={dtype} params={model.num_parameters():,} max_iters={args.max_iters}")

    block_size = cfg.block_size
    batch_size = TRAIN_CONFIG["batch_size"]
    grad_accum = TRAIN_CONFIG["grad_accum_steps"]
    max_start = len(train_tokens) - block_size - 1
    t0 = time.time()

    for it in range(args.max_iters):
        lr = get_lr(it, args.max_iters)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            ix = rng.integers(0, max_start, size=(batch_size,))
            x = torch.from_numpy(
                np.stack([train_tokens[i : i + block_size] for i in ix]).astype(np.int64)
            ).to(device)
            y = torch.from_numpy(
                np.stack([train_tokens[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
            ).to(device)
            with amp_ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if (it + 1) % 50 == 0 or it == args.max_iters - 1:
            dev_loss = evaluate_full(model, val_tokens, block_size, batch_size, device, amp_ctx)
            elapsed = time.time() - t0
            print(
                f"step {it + 1:4d}/{args.max_iters} | lr={lr:.2e} | "
                f"train_loss={step_loss:.4f} | dev_loss={dev_loss:.4f} | "
                f"ppl={math.exp(dev_loss):.2f} | {elapsed:.1f}s"
            )

    final_dev_loss = evaluate_full(model, val_tokens, block_size, batch_size, device, amp_ctx)
    bpb = final_dev_loss * (len(val_tokens) / max(n_val_bytes, 1)) / math.log(2.0)
    print(
        f"\n[result] dev_val_loss={final_dev_loss:.6f} | neg_val_loss={-final_dev_loss:.6f} | "
        f"ppl={math.exp(final_dev_loss):.2f} | bpb={bpb:.4f}"
    )


if __name__ == "__main__":
    main()
