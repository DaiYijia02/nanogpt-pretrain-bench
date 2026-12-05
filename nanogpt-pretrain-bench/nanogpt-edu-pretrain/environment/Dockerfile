FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime@sha256:f785805521b2f224f5b6ce422a3e6f9cd581aca06599885f45902a7ea45791f6

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

RUN pip install --no-cache-dir \
        tiktoken==0.8.0 \
        openai==1.58.1 \
        httpx==0.28.1 \
        scikit-learn==1.5.2 \
        scipy==1.14.1 \
        beautifulsoup4==4.12.3 \
        lxml==5.3.0 \
        ftfy==6.3.1 \
        datasketch==1.6.5 \
        xxhash==3.5.0 \
    && mkdir -p /opt/tiktoken_cache /app/data /app/starter /app/output \
    && python3 -c "import tiktoken; tiktoken.get_encoding('gpt2')"

WORKDIR /app
COPY data/ /app/data/
COPY starter/ /app/starter/
RUN chmod +x /app/starter/smoke_train.py
