#!/usr/bin/env python3
"""Isolated Valkyrie verifier for nanogpt-edu-pretrain.

Reads the agent's pretraining dataset at /app/output/train.jsonl, validates its
format and token budget, trains a deterministic ~30M-parameter nanoGPT model
from scratch on GPU (or CPU fallback), evaluates exact cross-entropy loss on
the hidden held-out educational validation set (/tests/heldout_val.jsonl.gz),
and writes Valkyrie-compliant /logs/verifier/reward.json and details.json.
"""

from __future__ import annotations

import contextlib
import gzip
import inspect
import json
import math
import os
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

TRAIN_PATH = Path(os.environ.get("VERIFIER_TRAIN_PATH", "/app/output/train.jsonl"))
VAL_PATH = Path(os.environ.get("VERIFIER_VAL_PATH", "/tests/heldout_val.jsonl.gz"))
OUTPUT_DIR = Path(os.environ.get("VERIFIER_OUTPUT_DIR", "/logs/verifier"))

TRAIN_CONFIG = {
    "tokenizer": "gpt2",
    "eot_token": 50256,
    "vocab_size": 50304,
    "block_size": 256,
    "n_layer": 6,
    "n_head": 6,
    "n_embd": 384,
    "dropout": 0.1,
    "bias": False,
    "batch_size": 32,
    "grad_accum_steps": 2,
    "max_iters": 611,
    "learning_rate": 6e-4,
    "min_lr": 6e-5,
    "warmup_iters": 60,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "seed": 1337,
    "min_train_tokens": 100_000,
    "max_train_tokens": 3_500_000,
    "max_file_bytes": 25 * 1024 * 1024,
}

# Penalty values assigned when submission is missing, malformed, or out-of-budget.
# Worse than uniform random over 50,304 tokens (ln(50304) ~= 10.826).
PENALTY_VAL_LOSS = 12.0


@dataclass
class GPTConfig:
    block_size: int = TRAIN_CONFIG["block_size"]
    vocab_size: int = TRAIN_CONFIG["vocab_size"]
    n_layer: int = TRAIN_CONFIG["n_layer"]
    n_head: int = TRAIN_CONFIG["n_head"]
    n_embd: int = TRAIN_CONFIG["n_embd"]
    dropout: float = TRAIN_CONFIG["dropout"]
    bias: bool = TRAIN_CONFIG["bias"]


class LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = idx.device
        _, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def write_atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_outputs(
    status: str,
    val_loss: float,
    val_tokens: int,
    val_bytes: int,
    metadata: dict,
) -> None:
    clamped_loss = float(min(max(val_loss, 0.0), 30.0))
    neg_val_loss = round(-clamped_loss, 6)
    perplexity = round(math.exp(clamped_loss), 6)
    exp_neg_val_loss = round(math.exp(-clamped_loss), 8)
    tokens_per_byte = (val_tokens / val_bytes) if val_bytes > 0 else 0.25
    bpb = round(clamped_loss * tokens_per_byte / math.log(2.0), 6)

    rewards = {
        "reward": neg_val_loss,
        "val_loss": round(clamped_loss, 6),
        "exp_neg_val_loss": exp_neg_val_loss,
        "perplexity": perplexity,
        "bits_per_byte": bpb,
    }
    details = {
        "status": status,
        "scores": {k: {"value": v, "stderr": None} for k, v in rewards.items()},
        "metadata": metadata,
    }
    write_atomic_json(OUTPUT_DIR / "reward.json", rewards)
    write_atomic_json(OUTPUT_DIR / "details.json", details)


def open_text_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def tokenize_jsonl(
    path: Path,
    enc: tiktoken.Encoding,
    max_tokens: int | None = None,
) -> tuple[np.ndarray, int, int]:
    tokens: list[int] = []
    n_docs = 0
    total_bytes = 0
    eot = TRAIN_CONFIG["eot_token"]
    with open_text_maybe_gz(path) as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path.name}:{line_no}: invalid JSON ({err})") from err
            if not isinstance(rec, dict) or not isinstance(rec.get("text"), str):
                raise ValueError(f"{path.name}:{line_no}: each line must be a JSON object with string 'text'")
            text = rec["text"].strip()
            if not text:
                continue
            n_docs += 1
            total_bytes += len(text.encode("utf-8"))
            tokens.extend(enc.encode_ordinary(text))
            tokens.append(eot)
            if max_tokens is not None and len(tokens) > max_tokens:
                raise ValueError(
                    f"Dataset exceeds max token budget of {max_tokens:,} tokens (crossed at line {line_no})"
                )
    return np.array(tokens, dtype=np.uint16), n_docs, total_bytes


def get_lr(it: int, max_iters: int) -> float:
    lr = TRAIN_CONFIG["learning_rate"]
    min_lr = TRAIN_CONFIG["min_lr"]
    warmup = TRAIN_CONFIG["warmup_iters"]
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
    total_blocks = 0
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
        total_blocks += bs
    model.train()
    return total_loss / total_blocks


def run_verification() -> None:
    t0 = time.time()
    enc = tiktoken.get_encoding(TRAIN_CONFIG["tokenizer"])

    if not VAL_PATH.is_file():
        raise FileNotFoundError(f"Verifier missing held-out validation set at {VAL_PATH}")
    val_tokens, n_val_docs, n_val_bytes = tokenize_jsonl(VAL_PATH, enc)
    print(f"[verifier] Loaded held-out val: {n_val_docs:,} docs, {len(val_tokens):,} tokens, {n_val_bytes:,} bytes")

    # Validate agent submission
    if not TRAIN_PATH.is_file():
        msg = f"Missing agent submission file at {TRAIN_PATH}"
        print(f"[verifier] ERROR: {msg}")
        write_outputs("error", PENALTY_VAL_LOSS, len(val_tokens), n_val_bytes, {"error": msg})
        return

    file_size = TRAIN_PATH.stat().st_size
    if file_size == 0:
        msg = f"Submission file {TRAIN_PATH} is empty"
        print(f"[verifier] ERROR: {msg}")
        write_outputs("error", PENALTY_VAL_LOSS, len(val_tokens), n_val_bytes, {"error": msg})
        return

    if file_size > TRAIN_CONFIG["max_file_bytes"]:
        msg = f"Submission file too large: {file_size:,} bytes > limit {TRAIN_CONFIG['max_file_bytes']:,}"
        print(f"[verifier] ERROR: {msg}")
        write_outputs("error", PENALTY_VAL_LOSS, len(val_tokens), n_val_bytes, {"error": msg})
        return

    try:
        train_tokens, n_train_docs, n_train_bytes = tokenize_jsonl(
            TRAIN_PATH, enc, max_tokens=TRAIN_CONFIG["max_train_tokens"]
        )
    except ValueError as err:
        msg = f"Invalid submission dataset: {err}"
        print(f"[verifier] ERROR: {msg}")
        write_outputs("error", PENALTY_VAL_LOSS, len(val_tokens), n_val_bytes, {"error": msg})
        return

    if len(train_tokens) < TRAIN_CONFIG["min_train_tokens"]:
        msg = (
            f"Submission has too few tokens: {len(train_tokens):,} < minimum "
            f"{TRAIN_CONFIG['min_train_tokens']:,}"
        )
        print(f"[verifier] ERROR: {msg}")
        write_outputs(
            "error",
            PENALTY_VAL_LOSS,
            len(val_tokens),
            n_val_bytes,
            {"error": msg, "train_docs": n_train_docs, "train_tokens": int(len(train_tokens))},
        )
        return

    print(
        f"[verifier] Valid submission: {n_train_docs:,} docs | {len(train_tokens):,} tokens | "
        f"{file_size / 1e6:.2f} MB"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(TRAIN_CONFIG["seed"])

    cfg = GPTConfig()
    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizers(
        TRAIN_CONFIG["weight_decay"],
        TRAIN_CONFIG["learning_rate"],
        (TRAIN_CONFIG["beta1"], TRAIN_CONFIG["beta2"]),
        device,
    )
    n_params = model.num_parameters()
    print(f"[verifier] Training nanoGPT: params={n_params:,} device={device} ({gpu_name}) dtype={dtype}")

    max_iters = TRAIN_CONFIG["max_iters"]
    block_size = cfg.block_size
    batch_size = TRAIN_CONFIG["batch_size"]
    grad_accum = TRAIN_CONFIG["grad_accum_steps"]
    max_start = len(train_tokens) - block_size - 1
    loss_curve: list[dict[str, float]] = []

    train_t0 = time.time()
    last_train_loss = float("nan")
    for it in range(max_iters):
        lr = get_lr(it, max_iters)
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
        last_train_loss = step_loss

        if (it + 1) % 100 == 0 or it == max_iters - 1:
            elapsed = time.time() - train_t0
            print(f"[verifier] step {it + 1:4d}/{max_iters} | lr={lr:.2e} | train_loss={step_loss:.4f} | {elapsed:.1f}s")
            loss_curve.append({"step": it + 1, "train_loss": round(step_loss, 5)})

    val_loss = evaluate_full(model, val_tokens, block_size, batch_size, device, amp_ctx)
    elapsed_total = time.time() - t0
    if not math.isfinite(val_loss):
        msg = f"Non-finite validation loss ({val_loss}) during nanoGPT evaluation"
        print(f"[verifier] ERROR: {msg}")
        write_outputs("error", PENALTY_VAL_LOSS, len(val_tokens), n_val_bytes, {"error": msg})
        return

    print(
        f"[verifier] DONE | heldout_val_loss={val_loss:.6f} | reward={-val_loss:.6f} | "
        f"ppl={math.exp(val_loss):.2f} | elapsed={elapsed_total:.1f}s"
    )
    metadata = {
        "train_docs": n_train_docs,
        "train_tokens": int(len(train_tokens)),
        "train_bytes": n_train_bytes,
        "train_file_bytes": file_size,
        "val_docs": n_val_docs,
        "val_tokens": int(len(val_tokens)),
        "val_bytes": n_val_bytes,
        "model_params": n_params,
        "max_iters": max_iters,
        "final_train_loss": round(last_train_loss, 6) if math.isfinite(last_train_loss) else None,
        "train_loss_curve": loss_curve,
        "device": gpu_name,
        "dtype": str(dtype),
        "elapsed_sec": round(elapsed_total, 2),
    }
    write_outputs("success", val_loss, len(val_tokens), n_val_bytes, metadata)


def main() -> None:
    try:
        run_verification()
    except Exception as exc:
        traceback.print_exc()
        write_outputs(
            "error",
            PENALTY_VAL_LOSS,
            val_tokens=250_000,
            val_bytes=1_000_000,
            metadata={"error": f"Verifier exception: {type(exc).__name__}: {exc}"},
        )


if __name__ == "__main__":
    main()
