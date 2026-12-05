#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PYEOF'
"""Reference oracle data curation pipeline for nanogpt-edu-pretrain.

Steps:
1. Clean HTML markup, entities, mojibake, navigation/cookie/footer/ad boilerplate,
   and intra-document duplicate paragraphs to salvage dirty educational docs.
2. Apply heuristic pretraining quality filters (remove logs, JSON, CSV, SEO spam,
   base64 blocks, stubs, excessive symbols/repetition).
3. Perform exact (SHA-256) and fuzzy (MinHash LSH on 5-word shingles) deduplication.
4. Score educational relevance using a TF-IDF + LogisticRegression classifier
   (positive = dev_sample.jsonl, negative = low-scoring heuristic rejects + random background)
   combined with TF-IDF centroid similarity to dev_sample.jsonl.
5. Pack top-ranked unique educational documents cleanly up to the 3.5M token budget.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import tiktoken
from bs4 import BeautifulSoup
from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

try:
    import ftfy
except ImportError:
    ftfy = None

RAW_PATH = Path("/app/data/raw_pool.jsonl.gz")
DEV_PATH = Path("/app/data/dev_sample.jsonl")
OUT_PATH = Path("/app/output/train.jsonl")
MAX_TOKENS = 3_480_000
MAX_FILE_BYTES = 24_500_000

BOILERPLATE_PATTERNS = [
    re.compile(r"(?i)^cookie notice:.*$", re.MULTILINE),
    re.compile(r"(?i)^skip to main content.*$", re.MULTILINE),
    re.compile(r"(?i)^home\s*[>|/].*$", re.MULTILINE),
    re.compile(r"(?i)^share this article:.*$", re.MULTILINE),
    re.compile(r"(?i)^updated:.*reading time:.*$", re.MULTILINE),
    re.compile(r"(?i)^advertisement.*$", re.MULTILINE),
    re.compile(r"(?i)^\[advertisement.*\]$", re.MULTILINE),
    re.compile(r"(?i)^sponsored content:.*$", re.MULTILINE),
    re.compile(r"(?i)^subscribe to our.*newsletter.*$", re.MULTILINE),
    re.compile(r"(?i)^copyright\s*(\(c\)|©).*$", re.MULTILINE),
    re.compile(r"(?i)^you must be logged in to post a comment.*$", re.MULTILINE),
    re.compile(r"(?i)^comments\s*\(\d+\)\s*$", re.MULTILINE),
    re.compile(r"(?i)^tags:\s*#.*$", re.MULTILINE),
    re.compile(r"(?i)^back to top.*$", re.MULTILINE),
    re.compile(r"(?i)^follow us on instagram.*$", re.MULTILINE),
    re.compile(r"(?i)^terms\s*\|\s*privacy.*$", re.MULTILINE),
    re.compile(r"(?i)^search\.\.\.\s*$", re.MULTILINE),
    re.compile(r"(?i)^subscribe now\s*\|\s*log in\s*$", re.MULTILINE),
    re.compile(r"(?i)^menu\s*$", re.MULTILINE),
    re.compile(r"(?i)^archived copy #\d+.*$", re.MULTILINE),
    re.compile(r"(?i)^source mirror:\s*https?://.*$", re.MULTILINE),
    re.compile(r"(?i)^related articles:.*$", re.MULTILINE),
    re.compile(r"(?i)^-\s*(10 tips you won't believe|top 15 study hacks).*$", re.MULTILINE),
]


def clean_document(text: str) -> str:
    if not text:
        return ""
    # Strip HTML if markup is present
    if "<" in text and ">" in text and re.search(r"<(?:!DOCTYPE|html|body|div|p|header|nav|footer|aside|article|ul|li|h[1-6])\b", text, re.I):
        soup = BeautifulSoup(text, "lxml")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        for banner in soup.find_all(class_=re.compile(r"banner|sidebar|cookie|ad|promo", re.I)):
            banner.decompose()
        parts = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "h1", "h2", "h3", "article", "div"])]
        # Prefer <p> elements if they hold substantial content
        p_texts = [p.get_text(" ", strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]
        if sum(len(x) for x in p_texts) >= 400:
            text = "\n\n".join(p_texts)
        else:
            text = soup.get_text("\n", strip=True)

    text = html.unescape(text)
    if ftfy is not None:
        text = ftfy.fix_text(text)

    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub("", text)

    # Deduplicate identical paragraphs within a document & normalize whitespace
    seen_paras: set[str] = set()
    clean_paras: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line or line == "---":
            continue
        norm = re.sub(r"\s+", " ", line.lower())
        if len(norm) > 60 and norm in seen_paras:
            continue
        seen_paras.add(norm)
        clean_paras.append(line)

    return "\n\n".join(clean_paras).strip()


def passes_heuristics(text: str) -> bool:
    n = len(text)
    if n < 500 or n > 12000:
        return False
    # Reject structured logs / JSON / base64 / CSV / SEO spam
    if text.startswith("{") or "-----BEGIN DATA BLOCK-----" in text:
        return False
    if "BUY NOW!!" in text or "req_id=" in text or "latency_ms=" in text:
        return False
    words = text.split()
    if len(words) < 90:
        return False
    alpha = sum(c.isalpha() for c in text)
    if alpha / n < 0.70:
        return False
    ascii_ratio = sum(ord(c) < 128 for c in text) / n
    if ascii_ratio < 0.94:
        return False
    # Check digit / punctuation / uppercase ratios
    digits = sum(c.isdigit() for c in text)
    if digits / n > 0.12:
        return False
    upper_words = sum(1 for w in words if len(w) > 3 and w.isupper())
    if upper_words / len(words) > 0.08:
        return False
    # Check stopword presence (natural English prose)
    lower_words = [w.strip(".,!?;:\"'()[]").lower() for w in words]
    stopwords = {"the", "of", "and", "to", "in", "a", "is", "that", "for", "as", "with", "by", "on"}
    stop_hits = sum(1 for w in lower_words if w in stopwords)
    if stop_hits / len(words) < 0.14:
        return False
    # Check 4-gram repetition ratio
    if len(lower_words) >= 40:
        ngrams = [tuple(lower_words[i : i + 4]) for i in range(len(lower_words) - 3)]
        unique_ratio = len(set(ngrams)) / len(ngrams)
        if unique_ratio < 0.78:
            return False
    return True


def make_minhash(text: str, num_perm: int = 64) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    words = re.findall(r"[a-z0-9]+", text.lower())
    for i in range(0, max(1, len(words) - 4), 2):
        shingle = " ".join(words[i : i + 5])
        mh.update(shingle.encode("utf-8"))
    return mh


def main() -> None:
    dev_docs = []
    with DEV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                dev_docs.append(json.loads(line)["text"].strip())

    cleaned_candidates: list[str] = []
    rejected_negatives: list[str] = []

    with gzip.open(RAW_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)["text"]
            cleaned = clean_document(raw)
            if passes_heuristics(cleaned):
                cleaned_candidates.append(cleaned)
            elif len(raw) >= 120:
                rejected_negatives.append(raw[:3000])

    # Exact deduplication
    seen_exact: set[str] = set()
    exact_unique: list[str] = []
    for doc in cleaned_candidates:
        h = hashlib.sha256(re.sub(r"\s+", " ", doc.lower()).encode("utf-8")).hexdigest()
        if h not in seen_exact:
            seen_exact.add(h)
            exact_unique.append(doc)

    # Fuzzy deduplication via MinHash LSH (keep longer/cleaner doc)
    exact_unique.sort(key=len, reverse=True)
    lsh = MinHashLSH(threshold=0.65, num_perm=64)
    deduped: list[str] = []
    for i, doc in enumerate(exact_unique):
        mh = make_minhash(doc, num_perm=64)
        if not lsh.query(mh):
            lsh.insert(f"d{i}", mh)
            deduped.append(doc)

    print(
        f"[solve] cleaned={len(cleaned_candidates):,} exact_unique={len(exact_unique):,} "
        f"fuzzy_unique={len(deduped):,}"
    )

    # Rank documents by educational quality using TF-IDF similarity + PU classifier
    vec = TfidfVectorizer(
        max_features=25000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        stop_words="english",
    )
    all_texts = dev_docs + deduped + rejected_negatives[:800]
    X_all = vec.fit_transform(all_texts)
    n_dev = len(dev_docs)
    n_cand = len(deduped)
    X_dev = X_all[:n_dev]
    X_cand = X_all[n_dev : n_dev + n_cand]
    X_neg = X_all[n_dev + n_cand :]

    # 1) Centroid cosine similarity to dev_sample
    centroid = np.asarray(X_dev.mean(axis=0)).ravel()
    centroid /= max(np.linalg.norm(centroid), 1e-8)
    sim_scores = np.asarray(X_cand @ centroid).ravel()

    # 2) Classifier distinguishing dev_sample from rejected/bottom candidates
    from scipy.sparse import vstack

    rng = np.random.default_rng(42)
    low_sim_idx = np.argsort(sim_scores)[: min(300, n_cand // 4)]
    X_train_clf = vstack([X_dev, X_cand[low_sim_idx], X_neg[:300]])
    y_train_clf = np.array([1] * n_dev + [0] * (len(low_sim_idx) + min(300, X_neg.shape[0])))
    clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
    clf.fit(X_train_clf, y_train_clf)
    clf_probs = clf.predict_proba(X_cand)[:, 1]

    # Combined score
    z_sim = (sim_scores - sim_scores.mean()) / max(sim_scores.std(), 1e-8)
    z_clf = (clf_probs - clf_probs.mean()) / max(clf_probs.std(), 1e-8)
    combined = 0.55 * z_clf + 0.45 * z_sim

    order = np.argsort(-combined)
    enc = tiktoken.get_encoding("gpt2")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_bytes = 0
    written_docs = 0

    with OUT_PATH.open("w", encoding="utf-8") as out:
        for idx in order:
            doc = deduped[int(idx)]
            n_toks = len(enc.encode_ordinary(doc)) + 1
            line = json.dumps({"text": doc}, ensure_ascii=False) + "\n"
            line_bytes = len(line.encode("utf-8"))
            if total_tokens + n_toks > MAX_TOKENS or total_bytes + line_bytes > MAX_FILE_BYTES:
                continue
            out.write(line)
            total_tokens += n_toks
            total_bytes += line_bytes
            written_docs += 1
            if total_tokens >= MAX_TOKENS - 500:
                break

    print(
        f"[solve] Wrote {written_docs:,} docs | {total_tokens:,} tokens | "
        f"{total_bytes / 1e6:.2f} MB -> {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
PYEOF
