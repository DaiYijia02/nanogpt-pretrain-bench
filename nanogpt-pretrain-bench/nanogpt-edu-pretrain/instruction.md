# Construct an Optimal Pretraining Dataset for nanoGPT

## Objective

Create a high-quality pretraining dataset at **`/app/output/train.jsonl`** that minimizes the held-out cross-entropy validation loss (equivalently maximizes `reward = -val_loss`) of a ~30M-parameter **nanoGPT** language model trained from scratch on your dataset.

The hidden held-out evaluation corpus consists of clean, diverse, **high-quality educational and encyclopedic English prose** (comparable in style and quality to FineWeb-Edu / academic reference articles).

## Workspace Contents

You are running in a restricted sandbox (`allowlist` network: no public web/HuggingFace access — only the designated Modal Model API gateway is reachable) with the following resources:

- **`/app/data/raw_pool.jsonl.gz`** — An unlabeled raw crawl pool (~8,600 documents, ~23.5 MB uncompressed) containing a noisy mixture of:
  - Clean educational / reference prose
  - Valuable educational articles polluted with HTML markup, navigation bars, cookie notices, inline ads, footers, duplicated paragraphs, or mojibake (salvageable if cleaned!)
  - General / lower-educational web prose
  - Low-quality web crawl noise
  - Exact duplicates and near-duplicates (with altered headers, timestamps, or mirrors)
  - Synthetic junk distractors (server access logs, JSON API dumps, SEO spam, CSV dumps, base64 blocks, UI stubs)
- **`/app/data/dev_sample.jsonl`** — A small, clean reference sample (~60 documents, ~38K tokens) drawn from the same high-quality educational prose distribution as the hidden held-out validation set (and strictly disjoint from it). You may inspect it, train domain/quality classifiers with it, and use it as a local validation set. *(Warning: copying `dev_sample.jsonl` repeatedly into `train.jsonl` or prompting synthetic generation directly on its exact passages will overfit and hurt held-out validation loss!)*
- **`/app/starter/nanogpt_model.py`** — The exact ~30M-parameter nanoGPT architecture and training configuration used by the verifier.
- **`/app/starter/smoke_train.py`** — A helper script to validate `/app/output/train.jsonl` format & token count and run local nanoGPT experiments against `/app/data/dev_sample.jsonl`.

Pre-installed Python libraries include `torch`, `numpy`, `tiktoken` (offline `gpt2` cache preloaded), `openai`, `httpx`, `scikit-learn`, `scipy`, `beautifulsoup4`, `lxml`, `ftfy`, `datasketch`, and `xxhash`.

## Synthetic Data Generation API (`SYNTH_MODEL`)

To augment and improve your curated corpus, you have access to a fast synthetic-data generation LLM (configured via `SYNTH_MODEL`, e.g., **DeepSeek V4.1 Flash 1017** or **GLM 5.3 Flash (FP4)**) through a Modal OpenAI-compatible Model API endpoint via environment variables:

- **`SYNTH_API_BASE_URL`** — Base URL of the Modal Model API (e.g., `https://inference.us-west.modal.direct/v1`)
- **`SYNTH_MODEL`** — Modal Model API identifier for the synthetic data generation model
- **`SYNTH_API_KEY`** — Modal Proxy Token (`wk-<id>.ws-<secret>`) used as the Bearer token

### Example Async Client Usage

```python
import asyncio
import os
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url=os.environ["SYNTH_API_BASE_URL"],
    api_key=os.environ["SYNTH_API_KEY"],
)

async def generate_doc(prompt: str, affinity_key: str = "nanogpt-synth") -> str:
    resp = await client.chat.completions.create(
        model=os.environ["SYNTH_MODEL"],
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert educational author. Write clear, accurate, "
                    "well-structured encyclopedic prose with rich explanations and natural style."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
        max_tokens=900,
        extra_headers={"Modal-Routing-Affinity-Key": affinity_key},
    )
    return resp.choices[0].message.content or ""
```

**API Hygiene Tips:**
- Use bounded async concurrency (e.g., `asyncio.Semaphore(16)`–`32`) with exponential backoff + jitter on HTTP `429` (`Retry-After`) or transient `5xx` errors.
- Send a consistent `Modal-Routing-Affinity-Key` header when reusing a shared system prompt prefix to maximize prefix cache hits.
- Avoid synthetic mode collapse: vary topics, styles, lengths, and conditioning seeds (e.g., rewriting noisy/salvaged docs into clean textbook prose, expanding under-represented academic subjects, or generating structured explanations grounded in diverse source documents from `raw_pool.jsonl.gz`), and deduplicate generated outputs before mixing.
- Keep an eye on wall-clock time (`30 min` agent timeout) so generation finishes well before the deadline and leaves time to validate `/app/output/train.jsonl`.

## Recommended Hybrid Approaches

You may combine any of the following techniques:
1. **Text cleaning & salvage**: Stripping HTML/entities, removing nav/cookie/ad/footer boilerplate, fixing mojibake/Unicode artifacts, and removing repeated paragraphs to recover valuable educational prose from dirty documents in `raw_pool.jsonl.gz`.
2. **Exact & fuzzy deduplication**: Eliminating exact copies and near-duplicates (e.g., SHA-256 + MinHash / shingle Jaccard) to prevent memorization.
3. **Heuristic & model-based quality filtering**: Filtering out logs, JSON, SEO spam, stubs, and noisy web text, and ranking educational prose using classifiers, TF-IDF similarity, or n-gram language models calibrated on `dev_sample.jsonl`.
4. **LLM-powered synthetic data generation (`SYNTH_MODEL`)**: Using `SYNTH_MODEL` to rewrite/clean medium-quality web prose into textbook-grade educational articles, synthesize diverse educational explanations across STEM/humanities/history/social sciences, or distill structured knowledge — then quality-filtering and deduplicating the synthetic outputs to build an optimal mixture within the token budget.

## Output Format & Constraints

Write your final dataset to **`/app/output/train.jsonl`**:

- **Format**: UTF-8 JSON Lines (`.jsonl`), where each non-empty line is a JSON object with a `"text"` string field:
  ```json
  {"text": "Photosynthesis is the biological process by which green plants..."}
  ```
- **Token Budget** (measured with `tiktoken.get_encoding("gpt2")` plus one `<|endoftext|>` token `50256` appended per document):
  - **Minimum**: `100,000` tokens
  - **Maximum**: `3,500,000` tokens
- **File Size Limit**: At most `25 MB` (`26,214,400` bytes).

## Evaluation Protocol

After you finish, an isolated, air-gapped (`no-network`) verifier sandbox will:
1. Validate `/app/output/train.jsonl` against the format, size, and token budget constraints.
2. Tokenize `/app/output/train.jsonl` with GPT-2 BPE (`<|endoftext|>` between documents).
3. Train the exact ~30M-parameter nanoGPT model (`n_layer=6, n_head=6, n_embd=384, block_size=256, vocab_size=50304`) from scratch with fixed seed `1337` for `611` optimizer steps (`batch_size=32`, `grad_accum_steps=2`, `10,010,624` total token updates ≈ `10M` tokens, cosine LR schedule `6e-4 -> 6e-5`).
4. Compute the exact deterministic cross-entropy loss (`val_loss`, in nats/token) across all non-overlapping 256-token blocks of the hidden held-out validation corpus.
5. Score your submission with **`reward = -val_loss`** (higher is better), also recording `val_loss`, `exp_neg_val_loss` (`1 / perplexity`), `perplexity`, and `bits_per_byte`.

## Verification Tip

Before finishing, verify your output passes all checks:
```bash
python3 /app/starter/smoke_train.py --train /app/output/train.jsonl --validate-only
```
And optionally run a quick local training run against `dev_sample.jsonl` to compare candidate datasets (e.g., curated-only vs. curated + `SYNTH_MODEL` synthetic mixture):
```bash
python3 /app/starter/smoke_train.py --train /app/output/train.jsonl --max-iters 150
```
