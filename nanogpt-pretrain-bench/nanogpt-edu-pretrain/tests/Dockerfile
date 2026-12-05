FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime@sha256:f785805521b2f224f5b6ce422a3e6f9cd581aca06599885f45902a7ea45791f6

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

RUN pip install --no-cache-dir tiktoken==0.8.0 \
    && mkdir -p /opt/tiktoken_cache /app/output /logs/verifier /tests \
    && python3 -c "import tiktoken; tiktoken.get_encoding('gpt2')"

COPY . /tests/
RUN chmod +x /tests/test.sh
