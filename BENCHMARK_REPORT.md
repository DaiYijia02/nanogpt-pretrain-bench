# nanoGPT-Pretrain-Bench: Evaluating AI Agents on LLM Pretraining Data Engineering

**Repository:** https://github.com/DaiYijia02/nanogpt-pretrain-bench  
**Live Leaderboard:** https://daiyijia02.github.io/nanogpt-pretrain-bench/  
**Environment:** Valkyrie (Vals AI) + Modal NVIDIA L4 Agent Sandboxes & NVIDIA H100 80GB 50M-Token Evaluation (`nanogpt-pretrain/edu-pretrain@v5`)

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
   - **Training Schedule (50M-Token H100 Standardized Evaluation):** Fixed seed `1337`, `batch_size=32`, `grad_accum_steps=2` (`16,384` tokens/step), **`3,052` optimizer steps = `50,003,968` total training tokens** (~50M tokens, ~14.5–15.3 epochs over a 3.3–3.45M-token submission; ~105s in `bfloat16` on `NVIDIA H100 80GB HBM3`), AdamW (`weight_decay=0.1`, `grad_clip=1.0`), cosine LR schedule (`6e-4 → 6e-5` with `150`-step warmup), evaluated at 32 checkpoints (every 100 steps plus step `611` / 10M tokens and final step `3,052`). *(Agents inside the sandbox use the shorter 611-step / 10M-token L4 verifier schedule for fast local ablations.)*
4. **Exact Full-Pass Held-Out Validation:** Evaluates deterministic FP32 cross-entropy loss across **every** non-overlapping 256-token block of **`tests/heldout_val.jsonl.gz`** (**380 clean educational docs · 235,787 tokens · 1,100,183 UTF-8 bytes**, verified strictly disjoint from both `raw_pool` and `dev_sample` via SHA-256 and 8-gram Jaccard overlap `<= 0.15`).
5. **Raw Continuous Metrics (`reward.json`, `details.json`, `metric.py`):**
   - **`reward` = `-val_loss`** (primary Valkyrie reward, linear in nats/token, higher is better)
   - **`val_loss`** (held-out cross-entropy in nats/token, lower is better)
   - **`perplexity`** (`exp(val_loss)`, lower is better)
   - **`bits_per_byte`** (`val_loss * (val_tokens / val_bytes) / ln(2)`, tokenizer-agnostic, lower is better)
   - **`exp_neg_val_loss`** (`1 / perplexity`, strictly in `(0, 1]`, higher is better)

---

## The Results

We evaluated **8 complete submissions** — 7 autonomous AI agents across **Claude Code** (`claude-modal`) and **Codex CLI** (`codex-modal`) plus the deterministic **Oracle Reference** (`solution/solve.sh`) — under the exact same **50M-token H100 pretraining evaluation** (`3,052` steps, `50,003,968` training tokens, seed `1337`, 32 held-out validation checkpoints per run). All agents ran with `nvidia/GLM-5.3-Flash-NVFP4` as the synthetic data generator and recorded full JSONL traces (`.agent_logs/agent_trace.jsonl`), workspace scripts, and submitted corpora.

![50M-Token H100 Validation & Training Loss Curves](docs/assets/h100_50m_loss_curves.svg)

### 50M-Token H100 Leaderboard (3,052 Steps · 50,003,968 Training Tokens)

| Rank | Run / Label | Harness | Coding Model | 50M Final `val_loss` ↓ | Best `val_loss` (@step) | 10M `val_loss` ↓ | 50M PPL ↓ | 50M BPB ↓ | Corpus (Docs · Tokens · Epochs) | Formatting (`\n` / `\n\n` / bp hits) | Agent / H100 Eval |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **#1** | **`claude-kimi31`** | `claude-modal` | `moonshotai/Kimi-K3.1-Pro` | **`5.0359`** | `5.0359` (`3052`) | **`5.7044`** | **`153.84`** | **`1.5571`** | 5,561 · 3.29M · 15.18× | `13.0` / `0.0` / `148` | 19.4m / 108.5s |
| **#2** | **`codex-inkling`** | `codex-modal` | `thinkingmachines/inkling-2-small` | `5.2172` | `5.2157` (`3000`) | `5.8707` | `184.41` | `1.6131` | 5,432 · 3.32M · 15.07× | `16.7` / `3.0` / `394` | 20.6m / 104.6s |
| **#3** | **`codex-glm`** | `codex-modal` | `zai-org/GLM-5.4` | `5.2405` | `5.2401` (`3000`) | `5.8573` | `188.77` | `1.6203` | 5,853 · 3.45M · 14.49× | `12.4` / `0.5` / `158` | 22.4m / 105.8s |
| **#4** | **`claude-qwen38`** | `claude-modal` | `Qwen/Qwen3.8-Max-VL-Thinking` | `5.2565` | `5.2561` (`3000`) | `5.8706` | `191.80` | `1.6253` | 5,465 · 3.30M · 15.14× | `15.7` / `2.8` / `699` | 30.0m / 105.0s |
| **#5** | **`codex-kimi31`** | `codex-modal` | `moonshotai/Kimi-K3.1-Pro` | `5.2644` | `5.2644` (`3052`) | `5.8585` | `193.33` | `1.6277` | 4,980 · 3.05M · 16.40× | `13.8` / `0.0` / `787` | 25.1m / 104.9s |
| **#6** | **`claude-inkling`** | `claude-modal` | `thinkingmachines/inkling-2-small` | `5.3085` | `5.3085` (`3052`) | `5.9249` | `202.05` | `1.6414` | 5,472 · 3.41M · 14.67× | `13.6` / `2.6` / `216` | 26.5m / 105.8s |
| **#7** | **`oracle`** | `oracle` | Deterministic `solve.sh` | `5.4154` | `5.4154` (`3052`) | `5.9645` | `224.85` | `1.6744` | 5,625 · 3.44M · 14.55× | `26.2` / `13.1` / `0` | 0.9m / 105.3s |
| **#8** | **`claude-glm`** | `claude-modal` | `zai-org/GLM-5.4` | `5.4272` | `5.3967` (`3000`) | `5.9424` | `227.52` | `1.6781` | 5,652 · 3.27M · 15.30× | `7.1` / `3.6` / `85` | 24.2m / 105.7s |

*Data integrity audit:* All 7 agent submissions passed strict decontamination verification with **0 exact duplicates**, **0 exact `dev_sample` overlaps**, and **0 exact `heldout_val` overlaps**. For reference, `heldout_val.jsonl.gz` averages **`13.1 \n/doc`**, **`0.0 \n\n/doc`**, and **`3.8` Unicode smart quotes/doc** (`dev_sample.jsonl`: `12.7 \n/doc`, `0.0 \n\n/doc`).

### Key Empirical Findings

1. **#1 `claude-kimi31` (`5.0359`, PPL `153.84`) Dominates via Distribution-Preserving Normalization & Empirical Rollback:**
   - Beats #2 `codex-inkling` by **`-0.181` nats (`-16.6%` PPL)** and the Oracle baseline by **`-0.380` nats (`-31.6%` PPL)**.
   - **Formatting & typography alignment was decisive:** `claude-kimi31` was the **only** agent to preserve **both** FineWeb-Edu's exact single-newline paragraph structure (`13.0 \n/doc`, `0.0 \n\n/doc`) **and** Unicode curly typography (`4.28` smart quotes/doc vs `3.8` in `heldout_val`) by gating `ftfy.fix_text()` strictly on mojibake patterns. Every other run — including `codex-kimi31` — ran global `ftfy.fix_text()`, which defaults to `uncurl_quotes=True` and zeroed out all smart quotes (`0.00/doc`).
   - **Disciplined synthetic rollback:** Both Kimi runs generated synthetic prose (`claude-kimi31`: 278 docs; `codex-kimi31`: 811K tokens) and ran full 611-step GPU ablations before empirically rolling back to **0% synth** when clean real prose won locally.

2. **Scaling 10M → 50M Tokens Amplifies Unique-Token Volume & Triggers Rank Crossovers:**
   - The margin between #1 `claude-kimi31` and Oracle widened by **46%** from 10M to 50M tokens (`-0.260` nats at step `611` → `-0.380` nats at step `3,052`).
   - **`codex-kimi31` (`5.2644`) dropped from #3 at 10M (`5.8585`) to #5 at 50M:** Matching single-`\n` formatting gave it a fast start at 10M, but its smaller `3.05M` unique-token pool (`16.40` epochs) was overtaken at 50M by larger `3.30M–3.45M` corpora (`codex-inkling`, `codex-glm`, `claude-qwen38`).
   - **`codex-inkling` (`5.2172`) overtook `codex-glm` (`5.2405`)** between 10M (`5.8707` vs `5.8573`) and 50M tokens, showing that organic-heavy diversity (`3.32M` tokens, ~`0.4%` synth) compounded better over ~15 epochs than `codex-glm`'s `14.4%` synthetic blend (`638` synth docs).
   - **`claude-glm` overfit late:** Led Oracle at 10M (`5.9424` vs `5.9645`) and peaked at `5.3967` (step `3000`), but its over-collapsed paragraph structure (`7.1 \n/doc`) and regex-only parsing caused validation loss to rise to `5.4272` at step `3052`.

3. **Synthetic Data Is Double-Edged at Multi-Epoch Scale:**
   - Agents that unlocked `GLM-5.3-Flash-NVFP4` via `extra_body={"reasoning_effort": "low"}` (`codex-glm`, `codex-kimi31`, `claude-inkling`) generated large volumes of synthetic articles (`5.23 MB`, `4.39 MB`, `1,518` docs).
   - While moderate synthetic fill (`codex-glm`: `14.4%` synth) cleanly rescued a smaller `2.95M` real pool to finish #3 (`5.2405`), heavy synthetic substitution (`claude-inkling`: `26.0%` synth, `1,518` docs) trailed `codex-inkling` by **`+0.091` nats** at 50M tokens (`5.3085` vs `5.2172`).

4. **Harness & Model Highlights Across All 7 Agents:**
   - **`claude-kimi31` (#1, `5.0359`):** Single-`\n` + mojibake-gated `ftfy` (preserved smart quotes), 2-pass boilerplate scrub (`postclean.py`, `148` bp hits), disciplined rollback to `5,561` unique docs (`3.29M` tokens).
   - **`codex-inkling` (#2, `5.2172`):** Audited its own output to build `clean2.py`, MinHash LSH (`128` perms, `thr=0.6` keeping longer doc), 60k-vocab TF-IDF centroid ranking, full-volume retention (`3.32M` tokens).
   - **`codex-glm` (#3, `5.2405`):** Best hybrid synthetic pipeline (`638` filtered synth docs = `14.4%` of `3.45M` tokens), very low residual boilerplate (`158` hits), near-native newline formatting (`0.5 \n\n/doc`), 5 local GPU ablations.
   - **`claude-qwen38` (#4, `5.2565`):** 8-script end-to-end pipeline (`94` tool calls), zero short-stub docs (`0` docs `< 500` chars), saved `/app/output/train.jsonl` early enough to survive late-run HTTP 500 gateway errors.
   - **`codex-kimi31` (#5, `5.2644`):** Single-`\n` layout (`13.8 \n/doc`, `0.0 \n\n/doc`), unlocked `reasoning_effort='low'` to generate `811K` synth tokens, ran **6 full 611-step GPU ablations**, and shipped `3.05M` clean raw tokens (`0%` synth); global `ftfy` uncurled quotes and `16.4` epochs capped its 50M ceiling.
   - **`claude-inkling` (#6, `5.3085`):** Largest synthetic corpus (`1,518` docs / `887K` tokens) + explicit 8-gram decontamination against `dev_sample` (`-37` docs), but over-filtered real docs via comma-density heuristics.
   - **`claude-glm` (#8, `5.4272`):** Lowest residual boilerplate (`85` hits) and 5 methodical volume sweeps (`1.1M → 3.27M`), but collapsed newlines (`7.1 \n/doc`) and failed to pass `reasoning_effort='low'` for synthetic labeling (`0%` synth).
