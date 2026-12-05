# nanoGPT-Pretrain-Bench: Evaluating AI Agents on LLM Pretraining Data Engineering

**Repository:** https://github.com/DaiYijia02/nanogpt-pretrain-bench  
**Live Leaderboard:** https://daiyijia02.github.io/nanogpt-pretrain-bench/  
**Environment:** Valkyrie (Vals AI) + Modal NVIDIA L4 GPUs (`nanogpt-pretrain/edu-pretrain@v5`)

---

## What We Measure

**nanoGPT-Pretrain-Bench** measures whether an autonomous AI agent can act as a **pretraining data engineer** — taking a noisy, web-scale-like crawl pool and an LLM synthetic-data API, and constructing a fixed-budget pretraining corpus that **minimizes held-out cross-entropy validation loss** when a language model is trained from scratch on that data.

Specifically, the benchmark tests five tightly coupled real-world ML capabilities in a single end-to-end loop:

1. **Data Cleaning & Salvage (not just throwing data away):** Recovering clean educational prose from documents corrupted with HTML tags/entities, navigation chrome, cookie banners, inline ads, footers, mojibake, and duplicated paragraphs.
2. **Exact & Fuzzy Deduplication:** Eliminating both exact copies and near-duplicates (altered headers, mirrors, timestamps) that otherwise cause memorization and hurt held-out generalization.
3. **Distribution & Quality Filtering:** Separating high-density educational/encyclopedic prose from medium web text, noisy crawl fragments, server logs, JSON payloads, CSV dumps, base64 blocks, and SEO spam using heuristics, classifiers, or language-model scoring calibrated on a small reference sample.
4. **LLM-Powered Synthetic Data Generation & Mixing:** Using a fast, low-cost generator model (`SYNTH_MODEL`, e.g., `nvidia/GLM-5.3-Flash-NVFP4` via Modal Model API) to rewrite, distill, or synthesize diverse educational prose — while avoiding synthetic mode collapse and balancing real vs. synthetic data under a strict token budget.
5. **Empirical Experimentation & Discipline:** Designing fast local ablations on a GPU using the provided `smoke_train.py` harness, avoiding overfitting/leakage on the 60-document dev sample, managing a 30-minute wall-clock budget, and shipping a strictly valid final artifact (`/app/output/train.jsonl`).

---

## What Current Evals Miss

Most existing AI agent benchmarks fall into one of two narrow buckets — neither of which captures **open-ended, data-centric ML engineering**:

- **Software Engineering & Bug-Fixing Benchmarks (e.g., SWE-bench, HumanEval, Terminal-Bench):** Grade binary unit-test pass/fail on deterministic code edits. There is no distributional optimization, no noisy data triage, no data-vs-compute tradeoff, and no risk of statistical overfitting or Goodharting a dev metric.
- **Model-Centric ML Benchmarks (e.g., Kaggle/MLE-bench, kernel speedruns):** Focus primarily on model architecture tweaks, hyperparameter tuning, or tabular feature engineering. In modern LLM development, however, **data quality, deduplication, mixture ratios, and synthetic data pipelines** are often the single highest-leverage determinant of downstream capability — yet almost no agentic benchmark holds the model and training recipe fixed while grading the **dataset itself** via real from-scratch pretraining.
- **Static Quality Heuristics / LLM-as-a-Judge:** Evaluating synthetic or curated data with an LLM rubric judge is easily gamed (stylistic polish without distributional coverage or token diversity). The only ground-truth test of a pretraining dataset is **training a model from scratch on it and measuring held-out negative log-likelihood**.
- **Lack of Leakage-Proof Isolation & Real Execution:** Many data benchmarks allow public web access (letting agents download external corpora) or evaluate inside the agent's own container (allowing environment tampering). By combining an `allowlist`-only agent sandbox with Valkyrie's air-gapped `separate` GPU verifier, our benchmark forces genuine data engineering with zero test-set exposure.

---

## What's the Task

Inside a GPU-enabled Modal sandbox (`NVIDIA L4`, 4 vCPU, 16 GB RAM, 30-minute timeout, `network_mode = "allowlist"` permitting **only** Modal's inference gateway — no HuggingFace or public internet), the agent is given:

- **`/app/data/raw_pool.jsonl.gz`** — **8,597 unlabeled raw documents** (`23.52 MB` text, `8.9 MB` compressed) constructed from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and `HuggingFaceFW/fineweb` (`sample-10BT`) with realistic crawl corruptions:

  | Category (Hidden from Agent) | Docs | Share | Purpose |
  | :--- | ---: | ---: | :--- |
  | Clean Educational Prose (`fineweb-edu` top score) | 1,598 | 18.6% | High-signal clean educational articles |
  | Salvageable Dirty Educational Prose | 1,399 | 16.3% | High-signal edu text wrapped in HTML/cookies/nav/ads/mojibake/dup paragraphs |
  | Medium Web Prose | 1,500 | 17.4% | General English prose with lower educational density |
  | Noisy Web Crawl (`fineweb`) | 1,400 | 16.3% | Low-quality web fragments, ads, forum chatter |
  | Exact Duplicates | 900 | 10.5% | Repeated copies (memorization trap if not deduplicated) |
  | Near Duplicates | 600 | 7.0% | Header/mirror/timestamp-perturbed copies (requires fuzzy dedup) |
  | Synthetic Junk Distractors | 1,200 | 14.0% | Server logs, JSON dumps, SEO spam, CSV tables, base64 blocks, UI stubs |

- **`/app/data/dev_sample.jsonl`** — **60 clean educational documents** (~38K tokens), i.i.d. from the same target distribution as the hidden validation set and strictly disjoint from it. Useful for classifier calibration and local dev ablations — but copying it into training severely overfits and degrades held-out loss.
- **Synthetic Data Generation API (`SYNTH_MODEL`)** — OpenAI-compatible Modal Model API credentials (`SYNTH_API_BASE_URL`, `SYNTH_MODEL`, `SYNTH_API_KEY`) allowing high-concurrency async synthetic text generation (e.g., `nvidia/GLM-5.3-Flash-NVFP4` at ~$0.15/$0.50 per M tokens).
- **Starter Tooling (`/app/starter/`)** — Exact nanoGPT model spec (`nanogpt_model.py`) and local validator/dev trainer (`smoke_train.py`).

### Deliverable & Hard Constraints
Write **`/app/output/train.jsonl`** (UTF-8 JSONL, `{"text": "..."}` per line) satisfying:
- **Token budget:** `100,000` to `3,500,000` GPT-2 BPE tokens (`tiktoken.get_encoding("gpt2")` + `<|endoftext|>` per doc).
- **File size limit:** `<= 25 MB` (`26,214,400` bytes).

---

## How We Grade It

Grading runs inside Valkyrie's **`environment_mode = "separate"`**, **`network_mode = "no-network"`** verifier container on a Modal `NVIDIA L4` GPU (`tests/Dockerfile`, pinned by digest to `pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime@sha256:f7858055...`):

1. **Isolated Artifact Transfer:** Only `/app/output/train.jsonl` crosses from the agent sandbox into the verifier. The agent can never inspect `/tests/heldout_val.jsonl.gz` or tamper with PyTorch, tokenization, or training code.
2. **Strict Schema & Budget Validation:** Missing, malformed, or out-of-budget submissions receive a deterministic error status and fixed penalty (`val_loss = 12.0`, `reward = -12.0`, worse than uniform random `ln(50304) ≈ 10.83`).
3. **Deterministic From-Scratch nanoGPT Pretraining (`tests/train_and_eval.py`):**
   - **Architecture:** Karpathy-style nanoGPT with weight tying and PyTorch Flash/SDPA attention — `n_layer=6, n_head=6, n_embd=384, block_size=256, vocab_size=50304, dropout=0.1, bias=False` (**30,036,864 parameters**).
   - **Training Schedule (`@v5`):** Fixed seed `1337`, `batch_size=32`, `grad_accum_steps=2` (`16,384` tokens/step), **`611` optimizer steps = `10,010,624` total training tokens** (~10M tokens; ~2.3 min in `bfloat16` on `NVIDIA L4`), AdamW (`weight_decay=0.1`, `grad_clip=1.0`), cosine LR schedule (`6e-4 → 6e-5` with `60`-step warmup).
4. **Exact Full-Pass Held-Out Validation:** Evaluates deterministic FP32 cross-entropy loss across **every** non-overlapping 256-token block of **`tests/heldout_val.jsonl.gz`** (**380 clean educational docs · 235,787 tokens · 1,100,183 UTF-8 bytes**, verified strictly disjoint from both `raw_pool` and `dev_sample` via SHA-256 and 8-gram Jaccard overlap `<= 0.15`).
5. **Raw Continuous Metrics (`reward.json`, `details.json`, `metric.py`):**
   - **`reward` = `-val_loss`** (primary Valkyrie reward, linear in nats/token, higher is better)
   - **`val_loss`** (held-out cross-entropy in nats/token, lower is better)
   - **`perplexity`** (`exp(val_loss)`, lower is better)
   - **`bits_per_byte`** (`val_loss * (val_tokens / val_bytes) / ln(2)`, tokenizer-agnostic, lower is better)
   - **`exp_neg_val_loss`** (`1 / perplexity`, strictly in `(0, 1]`, higher is better)

---

## The Results

We evaluated a deterministic **Oracle Reference** (`solution/solve.sh`) alongside **10 agent × model configurations** across **Claude Code** (`claude-modal`) and **Codex CLI** (`codex-modal`) on Modal `NVIDIA L4` GPUs (all using `nvidia/GLM-5.3-Flash-NVFP4` as the synthetic data generator), recording full JSONL agent traces (`.agent_logs/agent_trace.jsonl`), workspace inventories, and verifier training curves.

### Completed & In-Flight Runs (Snapshot as of 2026-12-05 17:22 EST)

| Rank | Run / Label | Harness | Coding Model | Held-Out `val_loss` ↓ | Local Dev ↓ | Reward (`-val_loss`) ↑ | PPL ↓ | BPB ↓ | Submitted Corpus | Synth Share | Agent / Verifier | Status |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| **#1** | **`codex-inkling`** (`acc2a16a`) | `codex-modal` | `inkling-2-small` | **`6.0717`** | `6.130` | **`-6.0717`** | **`433.4`** | **`1.8773`** | 5,432 docs · 3.32M tok | 22 docs (~0.5%) | 20.6m / 2.9m | **Completed** |
| **#2** | **`codex-glm`** (`d5491480`) | `codex-modal` | `GLM-5.4` | **`6.0724`** | `6.140` | **`-6.0724`** | **`433.7`** | **`1.8775`** | 5,853 docs · 3.45M tok | 638 docs (~13%) | 22.4m / 2.9m | **Completed** |
| **#3** | **`claude-inkling`** (`67fb0038`) | `claude-modal` | `inkling-2-small` | `6.1083` | `6.172` | `-6.1083` | `449.6` | `1.8886` | 5,472 docs · 3.41M tok | 1,516 docs (~26%) | 26.5m / 2.9m | **Completed** |
| **#4** | **`claude-glm`** (`3ad2a1b1`) | `claude-modal` | `GLM-5.4` | `6.1151` | `6.184` | `-6.1151` | `452.6` | `1.8907` | 5,652 docs · 3.27M tok | 0 docs (0%) | 24.2m / 13.7m | **Completed** |
| **#5** | **Oracle (`solve.sh`)** (`65e8f615`) | `oracle` | Deterministic script | `6.3062` | — | `-6.3062` | `547.9` | `1.9498` | 5,625 docs · 3.44M tok | 0 docs (0%, 8.19M) | 0.9m / 2.0m | **Completed** |
| **#6** | **`codex-qwen38`** (`684f28d6`) | `codex-modal` | `Qwen3.8-Max-VL-Thinking` | `12.0000` | `6.200` | `-12.0000` | `162,755` | `3.7103` | Missing `train.jsonl` | 43/569 kept | 8.8m / 9.2m | **Failed Val** |
| — | `claude-qwen38`, `claude-kimi31`, `codex-kimi31` | Both | `Qwen3.8-Max` / `Kimi-K3.1-Pro` | *In progress* | — | — | — | — | Running on Modal | — | — | **Running** |
| — | `claude-deepseek`, `codex-deepseek` | Both | `DeepSeek-V4.1-Flash-1017` | *Error* | — | — | — | — | Agent exit code 1 | — | — | **Error** |

### Key Findings from Recorded Traces

1. **All 4 Submitting Agents Decisively Beat the Oracle (`6.0717–6.1151` vs. `6.3062`), and Codex Beat Claude Code on Both Models (~0.04 nats):**
   - **#1 `codex-inkling` (`6.0717`, PPL `433.4`)** won via **two-pass boilerplate scrubbing** (`clean.py` + `clean2.py`), MinHash LSH (`0.6` keeping longer doc), TF-IDF cosine ranking, and preserving full diversity (`3.32M` tokens, proving locally that `3.3M` beat `2.1M`: `6.13` vs `6.18`).
   - **#2 `codex-glm` (`6.0724`, PPL `433.7`, +0.0007 behind #1)** built the strongest hybrid synthetic pipeline: `5,215` salvaged unique docs + **~1,300 synthetic articles** generated via 32-way async `GLM-5.3-Flash-NVFP4` (`5.23 MB`), filtered down to **638 top synth docs (~450K tokens, ~13% of corpus)** across 5 full 611-step local GPU ablations (`trainA`..`trainFinal`).
   - **#3 `claude-inkling` (`6.1083`, PPL `449.6`)** generated the largest synthetic corpus (**1,516 filtered synth docs = 0.89M tokens / 26% of corpus**) plus explicit 8-gram decontamination against `dev_sample` (`-37` docs), beating its own real-only ablation (`6.172` vs `6.195`) while trailing Codex's cleaner organic-heavy mixtures by ~`0.036` nats.
   - **#4 `claude-glm` (`6.1151`, PPL `452.6`)** ran 5 full 611-step volume sweeps (`1.1M`→`6.287`, `2.0M`→`6.194`, `2.6M`→`6.192`, `3.27M`→`6.184`) and shipped organic-only (`0` synthetic docs), trailing `codex-glm` by `0.043` nats.

2. **Perfect Dev-to-Test Proxy Fidelity (Spearman ρ = 1.00):**
   - Every agent's 60-document local `dev_sample` loss predicted the hidden 380-document held-out validation ranking in **exact order**: `6.130 → 6.0717`, `6.140 → 6.0724`, `6.172 → 6.1083`, `6.184 → 6.1151` (consistent `~0.064` nat offset).

3. **Real Agentic Failure Modes Surfaced Clearly:**
   - **Delivery Failure (`codex-qwen38`):** Spent `8.8` minutes iterating (`dev_loss` `6.36 → 6.20`), noticed `synth.py` only kept `43/569` docs, said *"diagnosing the API responses now"*, and exited with status `0` **without ever running `assemble.py` to write `/app/output/train.jsonl`** → `-12.0` penalty.
   - **Rate-Limit & Harness Friction:** Early runs where coding agent and synthetic generator shared the same endpoint hit HTTP `429` starvation; decoupling `SYNTH_MODEL` to `GLM-5.3-Flash-NVFP4` resolved contention cleanly (though `DeepSeek-V4.1-Flash-1017` still experienced transient API disconnects).

4. **Benchmark Signal & Speed:**
   - Verifier grading takes `~2.4–2.9 min` on Modal `NVIDIA L4` for 10M tokens (`611` steps), is 100% deterministic, and produces clear, reproducible separation across harnesses, models, and data strategies.
