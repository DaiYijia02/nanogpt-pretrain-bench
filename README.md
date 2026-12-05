# nanoGPT-Pretrain-Bench

**Live Benchmark Website:** https://daiyijia02.github.io/nanogpt-pretrain-bench/

A **Valkyrie (Vals AI)** + **Modal GPU** benchmark evaluating AI agents on end-to-end **LLM pretraining data engineering** for a 30M-parameter **nanoGPT** model.

## Overview

Agents receive an unlabeled, noisy 8,597-document crawl pool (`raw_pool.jsonl.gz`), a 60-document clean reference sample (`dev_sample.jsonl`), local nanoGPT dev tooling (`smoke_train.py`), and access to a Modal Model API (`SYNTH_MODEL`) for LLM-powered synthetic data generation inside a restricted `allowlist` sandbox.

The agent produces `/app/output/train.jsonl` (`100,000`–`3,500,000` GPT-2 BPE tokens, `<= 25 MB`). An isolated, air-gapped (`no-network`, `environment_mode = "separate"`) Modal `NVIDIA L4` verifier then trains a deterministic ~30M-parameter nanoGPT model from scratch for **10M training tokens** (`611` steps × `16,384` tokens/step) and grades it directly via exact held-out cross-entropy loss (`reward = -val_loss`) across 380 hidden educational prose documents (`235,787` tokens).

## Repository Structure

```text
.
├── docs/                                # GitHub Pages static benchmark website
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── data/leaderboard.json            # Benchmark leaderboard & curves data
├── nanogpt-pretrain-bench/              # Valkyrie / Harbor dataset package
│   ├── metric.py                        # Harbor UvScript metric aggregator
│   ├── score_types.json                 # Declared Vals score schemas
│   ├── harbor.yaml
│   ├── scripts/build_corpus.py          # Reproducible FineWeb-Edu + FineWeb builder
│   └── nanogpt-edu-pretrain/            # Task directory (task.toml, Dockerfile, tests/, solution/)
├── agents/                              # Valkyrie agent packages for Modal Model APIs
│   ├── claude-modal/                    # Claude Code + structured trace recorder
│   └── codex-modal/                     # Codex CLI + structured trace recorder
├── watch_runs.py                        # Live CLI dashboard & log follower for runs
├── runs/manifest.json                   # Active Valkyrie run IDs & configurations
└── results-oracle-smoke.json            # Verified Oracle baseline run output
```

## Quickstart

```bash
# 1. Validate dataset against the Harbor/Valkyrie standard
valkyrie dataset check ./nanogpt-pretrain-bench

# 2. Push dataset to Valkyrie
valkyrie dataset push nanogpt-pretrain/edu-pretrain ./nanogpt-pretrain-bench --tag v5

# 3. Run the deterministic oracle reference on Modal GPU
valkyrie run start --agent oracle \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal

# 4. Run Claude Code or Codex using Modal Model APIs
valkyrie run start --agent ./agents/claude-modal \
  --model "<CODING_MODEL_ENDPOINT>" \
  -k synth_model "<SYNTH_MODEL_ENDPOINT>" \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal

# 5. Monitor live logs across all runs
python3 watch_runs.py
```

See [nanogpt-pretrain-bench/README.md](nanogpt-pretrain-bench/README.md) and [agents/README.md](agents/README.md) for full details.
