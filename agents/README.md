# Claude Code & Codex Agent Packages (Modal Model APIs)

These two Valkyrie agent packages run **Claude Code** (`claude-modal`) and **Codex CLI** (`codex-modal`) across two model tracks on Modal Model APIs, exposing `SYNTH_API_BASE_URL`, `SYNTH_MODEL`, and `SYNTH_API_KEY` inside the sandbox for LLM-driven synthetic pretraining data generation:

| Track | Coding Agent Model (`--model`) | Synthetic Data Generator (`-k synth_model`) |
| :--- | :--- | :--- |
| **DeepSeek** | **DeepSeek V4.1 Flash 1017** | **DeepSeek V4.1 Flash 1017** |
| **GLM** | **GLM 5.4** | **GLM 5.3 Flash (FP4)** |

## 1. Create the 3 Modal Model APIs (in Modal Dashboard or CLI)

Create shared Model APIs in Modal and note each endpoint hostname (e.g., `<endpoint>.us-west.modal.direct`):
- **DeepSeek V4.1 Flash 1017** (DeepSeek coding agent + synthetic data generator)
- **GLM 5.4** (GLM coding agent)
- **GLM 5.3 Flash (FP4 / NVFP4)** (GLM synthetic data generator)

## 2. Save Your Modal Proxy Token in Valkyrie

Combine your Modal Proxy Token ID (`wk-...`) and Secret (`ws-...`) separated by a period:

```bash
valkyrie secret set modal-proxy-token "wk-<id>.ws-<secret>"
```

## 3. Run All 4 Agent × Track Combinations

Replace the 3 endpoint placeholders with your Modal Model API hostnames (add `-k region eu-west` if your endpoints are in `eu-west`):

```bash
# 1) Claude Code + DeepSeek V4.1 Flash 1017 -> DeepSeek V4.1 Flash 1017
valkyrie run start \
  --agent ./agents/claude-modal \
  --model "<DEEPSEEK_1017_ENDPOINT>" \
  -k synth_model "<DEEPSEEK_1017_ENDPOINT>" \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal \
  --label claude-deepseek

# 2) Claude Code + GLM 5.4 -> GLM 5.3 Flash (FP4)
valkyrie run start \
  --agent ./agents/claude-modal \
  --model "<GLM_54_ENDPOINT>" \
  -k synth_model "<GLM_53_FLASH_FP4_ENDPOINT>" \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal \
  --label claude-glm

# 3) Codex + DeepSeek V4.1 Flash 1017 -> DeepSeek V4.1 Flash 1017
valkyrie run start \
  --agent ./agents/codex-modal \
  --model "<DEEPSEEK_1017_ENDPOINT>" \
  -k synth_model "<DEEPSEEK_1017_ENDPOINT>" \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal \
  --label codex-deepseek

# 4) Codex + GLM 5.4 -> GLM 5.3 Flash (FP4)
valkyrie run start \
  --agent ./agents/codex-modal \
  --model "<GLM_54_ENDPOINT>" \
  -k synth_model "<GLM_53_FLASH_FP4_ENDPOINT>" \
  --dataset nanogpt-pretrain/edu-pretrain@v5 \
  --provider modal \
  --label codex-glm
```
