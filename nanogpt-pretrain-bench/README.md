# nanoGPT Pretraining Dataset Benchmark (Valkyrie / Vals AI)

A Valkyrie/Harbor benchmark dataset evaluating an AI agent's ability to curate, clean, deduplicate, filter, mix, and optionally programmatically synthesize an optimal **pretraining dataset** for **nanoGPT** to minimize held-out cross-entropy validation loss on clean educational English prose.

## Directory Layout

```text
nanogpt-pretrain-bench/
├── metric.py                     # Harbor/Valkyrie dataset metric aggregator
├── score_types.json              # Declared score schemas (reward, val_loss, etc.)
├── harbor.yaml                   # Harbor job configuration
├── samples/
│   ├── details.json              # Sample Valkyrie TaskEvaluation output
│   └── reward.json               # Sample reward map
├── scripts/
│   └── build_corpus.py           # Reproducible HuggingFace FineWeb-Edu + FineWeb builder
└── nanogpt-edu-pretrain/
    ├── task.toml                 # Separate-verifier GPU task config (Modal-ready)
    ├── instruction.md            # Agent prompt & constraints
    ├── environment/
    │   ├── Dockerfile            # Offline PyTorch + data curation libs + cached gpt2 BPE
    │   ├── data/
    │   │   ├── raw_pool.jsonl.gz # 8,597 messy raw docs (~23.5 MB text / 9.4 MB gz)
    │   │   └── dev_sample.jsonl  # 60 clean educational reference docs (~160 KB)
    │   └── starter/
    │       ├── nanogpt_model.py  # Exact 30M nanoGPT architecture & hyperparams
    │       └── smoke_train.py    # Local validator & dev training harness
    ├── solution/
    │   └── solve.sh              # Reference cleaning + MinHash dedup + PU-classifier oracle
    └── tests/
        ├── Dockerfile            # Isolated pinned PyTorch CUDA verifier image
        ├── test.sh               # Executable verifier entrypoint
        ├── train_and_eval.py     # Deterministic 30M nanoGPT trainer & held-out evaluator
        └── heldout_val.jsonl.gz  # Secret 380-doc (~250K-token) held-out validation set
```

## Task Design

- **Offline Hybrid Setting (`network_mode = "no-network"`)**: The agent cannot access the internet or the hidden validation set (`/tests/heldout_val.jsonl.gz` only exists in the isolated `separate` verifier container). It can clean & salvage dirty educational documents, deduplicate exact & near-duplicates, filter noisy crawl/synthetic junk, rank quality using `dev_sample.jsonl`, and/or programmatically synthesize educational prose up to the **3,500,000-token** budget.
- **Anti-Tampering Isolation**: `[verifier] environment_mode = "separate"` transfers only `/app/output/train.jsonl` into a fresh GPU verifier container, preventing any tampering with PyTorch, tokenization, or training code.
- **Training & Evaluation**: Deterministic ~30M-parameter GPT-2 BPE nanoGPT (`n_layer=6, n_head=6, n_embd=384, block_size=256`, `611` steps × `16,384` tokens/step = `10.01M` training tokens, ~2–2.5 min on 1x L4/A10/T4 GPU).
- **Scoring**: Raw validation metrics reported directly:
  - `reward = -val_loss` (primary Valkyrie reward, higher is better)
  - `val_loss` (exact held-out cross-entropy in nats/token)
  - `exp_neg_val_loss` (`1 / perplexity` in `(0, 1]`)
  - `perplexity` (`exp(val_loss)`)
  - `bits_per_byte` (tokenizer-agnostic BPB)

## Quickstart with Valkyrie & Modal

### 1. Validate locally (no upload)

```bash
valkyrie dataset check ./nanogpt-pretrain-bench
```

### 2. Configure Modal sandbox provider (if not already set)

Register your `modal.json` credentials as a Valkyrie secret and configure Modal as the sandbox provider:

```bash
valkyrie secret set ModalSecrets --file ./modal.json
valkyrie provider set modal ModalSecrets
```

### 3. Publish the dataset to Valkyrie

```bash
valkyrie dataset push nanogpt-pretrain/edu-pretrain ./nanogpt-pretrain-bench --tag v1
```

### 4. Run an agent on the dataset

```bash
valkyrie run start --agent <your-agent> --dataset nanogpt-pretrain/edu-pretrain@v1
```

### Optional: CPU-only Agent Sandbox

By default, both `[environment]` and `[verifier.environment]` request `gpus = 1` (`gpu_types = ["l4", "a10", "t4"]`) so the agent can run fast local `smoke_train.py` ablations. If you prefer a cheaper CPU-only agent container while keeping GPU strictly for the verifier, remove `gpus` and `gpu_types` from `[environment]` in `nanogpt-edu-pretrain/task.toml`.
