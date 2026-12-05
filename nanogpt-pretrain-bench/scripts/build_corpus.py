#!/usr/bin/env python3
"""Build the raw pool, dev sample, and hidden held-out validation set for nanogpt-edu-pretrain.

Fetches real documents from HuggingFace's public datasets-server API:
  - HuggingFaceFW/fineweb-edu (sample-10BT): high-quality educational prose (score >= 4.0)
    and moderate-quality prose (score < 3.3).
  - HuggingFaceFW/fineweb (sample-10BT): general & noisy web crawl documents.

Produces three strictly disjoint datasets (verified by exact hash & 8-gram Jaccard overlap):
  1. nanogpt-edu-pretrain/tests/heldout_val.jsonl.gz  (hidden held-out validation set)
  2. nanogpt-edu-pretrain/environment/data/dev_sample.jsonl  (small agent dev sample)
  3. nanogpt-edu-pretrain/environment/data/raw_pool.jsonl.gz (messy raw pretraining pool)

All randomness is deterministically seeded so the dataset is reproducible.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SEED = 20261205
BASE_DIR = Path(__file__).resolve().parent.parent
TASK_DIR = BASE_DIR / "nanogpt-edu-pretrain"
ENV_DATA_DIR = TASK_DIR / "environment" / "data"
TESTS_DIR = TASK_DIR / "tests"

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

# Target counts
N_HELDOUT_VAL = 380       # ~300K-450K tokens of clean edu prose (hidden in tests/)
N_DEV_SAMPLE = 60         # ~50K tokens of clean edu prose (given to agent)
N_CLEAN_EDU = 1600        # Clean edu docs in raw_pool
N_DIRTY_EDU = 1400        # Salvageable edu docs wrapped in HTML/nav/cookie/mojibake noise
N_MEDIUM_WEB = 1500       # General web / lower-edu prose
N_NOISY_WEB = 1400        # Noisy web crawl docs
N_EXACT_DUP_COPIES = 900  # Exact duplicate injections (traps if agent doesn't deduplicate)
N_NEAR_DUP_COPIES = 600   # Near-duplicate injections (header/footer/1-line perturbations)
N_SYNTH_NOISE = 1200      # Logs, JSON dumps, SEO spam, gibberish, stubs, code/CSV noise


def fetch_hf_batch(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int = 100,
    retries: int = 5,
) -> list[dict]:
    params = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{HF_ROWS_URL}?{params}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nanogpt-pretrain-bench/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [r["row"] for r in data.get("rows", [])]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed fetching {dataset} offset={offset}: {err}") from err
            time.sleep(1.5 * (attempt + 1))
    return []


def fetch_rows_parallel(
    dataset: str,
    config: str,
    split: str,
    offsets: list[int],
    batch_size: int = 100,
    workers: int = 8,
) -> list[dict]:
    rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(fetch_hf_batch, dataset, config, split, off, batch_size): off
            for off in offsets
        }
        for fut in concurrent.futures.as_completed(futs):
            rows.extend(fut.result())
    return rows


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def doc_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 8) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    # Subsample deterministically for fast overlap checks
    shingles = {" ".join(words[i : i + k]) for i in range(0, len(words) - k + 1, 2)}
    return shingles


def is_clean_english_prose(text: str, min_chars: int = 800, max_chars: int = 6500) -> bool:
    if not text:
        return False
    text = text.strip()
    if not (min_chars <= len(text) <= max_chars):
        return False
    alpha = sum(c.isalpha() for c in text)
    if alpha / max(len(text), 1) < 0.72:
        return False
    ascii_ratio = sum(ord(c) < 128 for c in text) / max(len(text), 1)
    if ascii_ratio < 0.96:
        return False
    words = text.split()
    if len(words) < 130:
        return False
    # Avoid code/HTML-heavy docs in the clean set
    if text.count("{") + text.count("}") > 12 or text.count("<") > 10:
        return False
    return True


# ---------------------------------------------------------------------------
# Realistic dirty web wrappers (salvageable if cleaned!)
# ---------------------------------------------------------------------------
NAV_HEADERS = [
    "<header><nav>Home | About | Courses | Library | Contact | Sign In | Register</nav></header>\n",
    "Skip to main content\nMENU\nHome > Education > Articles > Reference\nSearch...\nSubscribe Now | Log In\n---\n",
    "COOKIE NOTICE: We use cookies and similar technologies to improve your browsing experience, personalize content, and analyze site traffic. By clicking 'Accept All', you consent to our use of cookies. [Accept All] [Reject Non-Essential] [Manage Preferences]\n\n",
    "<!DOCTYPE html><html><body><div class=\"site-wrapper\"><div class=\"top-banner\">Breaking: Spring Sale 40% Off Memberships!</div><article class=\"post-content\">\n",
    "Share this article: Facebook | Twitter | LinkedIn | Email | Print\nUpdated: March 14, 2024 | Reading time: 6 min\nAdvertisement - Continue Reading Below\n\n",
]

FOOTERS = [
    "\n\n---\nRelated Articles:\n- 10 Tips You Won't Believe\n- Top 15 Study Hacks for 2024\n- Subscribe to our weekly newsletter! Enter your email: [________] [Submit]\nCopyright (c) 2024 EduPortal Media Inc. All rights reserved. Privacy Policy | Terms of Service | Cookie Settings",
    "\n</article><aside class=\"sidebar\"><h3>Trending Now</h3><ul><li>Quiz: Test Your Knowledge</li><li>Download Our Free App</li></ul></aside><footer>&copy; 2024 KnowledgeHub LLC. All Rights Reserved.</footer></div></body></html>",
    "\n\nComments (0)\nYou must be logged in to post a comment. Sign in or create a free account.\nTags: #education #learning #science #history #reference\nBack to Top ^",
    "\n\nADVERTISEMENT\nSponsored Content: Compare top online degrees today! Click here to learn more.\nFollow us on Instagram, TikTok, YouTube, and X.\nTerms | Privacy | Do Not Sell My Personal Information",
]

MOJIBAKE_MAP = [
    ("'", "\u00e2\u20ac\u2122"),
    ('"', "\u00e2\u20ac\u0153"),
    ("—", "\u00e2\u20ac\u201d"),
    ("–", "\u00e2\u20ac\u201c"),
    (" ", "  "),
]


def pollute_salvageable_doc(text: str, rng: random.Random) -> str:
    """Wrap a high-quality educational doc in realistic cleanable web noise."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    mode = rng.choice(["html", "nav_footer", "cookie_dup_para", "mojibake_html", "inline_ads"])

    if mode == "html":
        body = "\n".join(
            f"<p>{p.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</p>"
            for p in paras
        )
        return rng.choice(NAV_HEADERS) + body + rng.choice(FOOTERS)

    if mode == "nav_footer":
        body = "\n\n\n".join(paras)
        return rng.choice(NAV_HEADERS) + body + rng.choice(FOOTERS)

    if mode == "cookie_dup_para":
        if len(paras) >= 3:
            dup_idx = rng.randrange(len(paras))
            paras.insert(dup_idx + 1, paras[dup_idx])
        body = "\n\n".join(paras)
        return NAV_HEADERS[2] + body + rng.choice(FOOTERS)

    if mode == "mojibake_html":
        corrupted = text.replace("'", "\u00e2\u20ac\u2122").replace('"', "\u00e2\u20ac\u0153")
        corrupted = corrupted.replace("&", "&amp;")
        return f"<div class=\"article-body\">\n{corrupted}\n</div>" + rng.choice(FOOTERS)

    # inline_ads
    out = []
    for i, p in enumerate(paras):
        out.append(p)
        if i > 0 and i % 3 == 0:
            out.append("[ADVERTISEMENT - Click here to subscribe to our daily digest!]")
    return rng.choice(NAV_HEADERS) + "\n\n".join(out) + rng.choice(FOOTERS)


def make_near_duplicate(text: str, rng: random.Random, copy_idx: int) -> str:
    """Create a near-duplicate with minor header/footer/URL/timestamp changes."""
    prefix = f"Archived copy #{copy_idx} | Accessed 2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} | ID:{rng.randint(10000,99999)}\n"
    suffix = f"\nSource mirror: https://mirror{rng.randint(1,50)}.example.org/doc/{rng.randint(1000,9999)}"
    paras = text.split("\n")
    if len(paras) > 2 and rng.random() < 0.5:
        # Slight perturbation on one line
        paras[0] = paras[0] + f" (rev {copy_idx})"
    return prefix + "\n".join(paras) + suffix


# ---------------------------------------------------------------------------
# Pure junk / off-domain distractors (should be filtered OUT)
# ---------------------------------------------------------------------------
SEO_KEYWORDS = [
    "best cheap deals", "discount promo code", "buy online free shipping",
    "top rated reviews 2024", "luxury hotel booking", "fast payday loans",
    "crypto trading signals", "weight loss miracle pills", "click here now",
    "limited time offer", "wholesale factory direct", "coupon voucher save 90%",
]

LOG_PATHS = [
    "/api/v2/auth/token", "/api/v2/users/profile", "/healthz", "/metrics",
    "/static/js/bundle.a83f1c.js", "/cdn/img/banner_728x90.webp", "/graphql",
]


def generate_synthetic_noise(rng: random.Random, idx: int) -> str:
    kind = idx % 6
    if kind == 0:
        # Server access logs
        lines = []
        for i in range(rng.randint(25, 65)):
            ip = f"{rng.randint(10,220)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}"
            code = rng.choice([200, 200, 201, 304, 400, 404, 500, 502])
            ms = rng.randint(2, 1850)
            path = rng.choice(LOG_PATHS)
            lines.append(
                f'2024-09-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z '
                f'INFO req_id={hashlib.md5(f"{idx}:{i}".encode()).hexdigest()[:12]} ip={ip} '
                f'method=GET path="{path}" status={code} latency_ms={ms} bytes={rng.randint(120, 95000)}'
            )
        return "\n".join(lines)

    if kind == 1:
        # JSON API payload dump
        records = []
        for i in range(rng.randint(12, 30)):
            records.append(
                {
                    "id": f"item_{idx}_{i}",
                    "sku": f"SKU-{rng.randint(100000,999999)}",
                    "price_cents": rng.randint(499, 89999),
                    "in_stock": rng.choice([True, False]),
                    "flags": [rng.choice(["sale", "featured", "clearance", "bulk"]) for _ in range(3)],
                    "checksum": hashlib.sha1(f"{idx}-{i}".encode()).hexdigest(),
                }
            )
        return json.dumps({"status": "ok", "page": rng.randint(1, 50), "items": records}, indent=2)

    if kind == 2:
        # Repetitive SEO keyword spam
        kws = rng.sample(SEO_KEYWORDS, k=5)
        lines = []
        for _ in range(rng.randint(18, 45)):
            k1, k2 = rng.choice(kws), rng.choice(kws)
            lines.append(f"BUY NOW!! {k1.upper()} | {k2} - Save up to {rng.randint(50,95)}% TODAY ONLY!!! >>>")
        return "\n".join(lines)

    if kind == 3:
        # CSV numeric table dump
        rows = ["timestamp,sensor_id,temp_c,humidity_pct,voltage_mv,crc32,flag"]
        for i in range(rng.randint(35, 80)):
            rows.append(
                f"{1710000000 + i * 60},S{rng.randint(100,999)},{rng.uniform(18,45):.2f},"
                f"{rng.uniform(20,90):.1f},{rng.randint(3100,3400)},{rng.randint(0, 2**32-1):08x},{rng.randint(0,3)}"
            )
        return "\n".join(rows)

    if kind == 4:
        # Base64 / hex / symbol gibberish
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
        chunks = ["".join(rng.choice(alphabet) for _ in range(76)) for _ in range(rng.randint(15, 35))]
        return "-----BEGIN DATA BLOCK-----\n" + "\n".join(chunks) + "\n-----END DATA BLOCK-----"

    # Very short stubs / fragmented UI crumbs
    stubs = [
        "Loading... Please wait.",
        "404 Not Found. The requested page could not be located on this server.",
        "Sign in | Forgot password? | Create account | Help Center",
        "Item added to cart. Proceed to checkout ($19.99 + tax).",
        "Click here to view full gallery (24 photos).",
        "Access Denied. Error code 1020.",
    ]
    return rng.choice(stubs)


def main() -> None:
    rng = random.Random(SEED)
    ENV_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TESTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Fetching real high-quality educational prose from HuggingFaceFW/fineweb-edu...")
    # Fetch 90 batches x 100 rows = 9,000 fineweb-edu rows to get plenty of score >= 4.0 and 3.0-3.3
    edu_offsets = [i * 100 for i in range(0, 90)]
    edu_rows = fetch_rows_parallel("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", edu_offsets)
    print(f"    Fetched {len(edu_rows)} rows from fineweb-edu.")

    print("2/4 Fetching general/noisy web documents from HuggingFaceFW/fineweb...")
    web_offsets = [i * 100 for i in range(0, 45)]
    web_rows = fetch_rows_parallel("HuggingFaceFW/fineweb", "sample-10BT", "train", web_offsets)
    print(f"    Fetched {len(web_rows)} rows from fineweb.")

    # Filter & deduplicate fineweb-edu candidates, then sort by educational score descending
    seen_hashes: set[str] = set()
    edu_candidates: list[dict] = []

    for row in edu_rows:
        text = (row.get("text") or "").strip()
        score = float(row.get("score") or 0.0)
        if not is_clean_english_prose(text):
            continue
        h = doc_hash(text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        edu_candidates.append({"text": text, "score": score, "url": row.get("url", "")})

    edu_candidates.sort(key=lambda d: d["score"], reverse=True)
    needed_high = N_HELDOUT_VAL + N_DEV_SAMPLE + N_CLEAN_EDU + N_DIRTY_EDU
    if len(edu_candidates) < needed_high:
        raise RuntimeError(f"Not enough clean edu docs: got {len(edu_candidates)}, need {needed_high}")

    high_edu = edu_candidates[:needed_high]
    med_edu = edu_candidates[needed_high:]
    print(
        f"    High-edu pool: {len(high_edu)} docs "
        f"(score range {high_edu[-1]['score']:.2f}..{high_edu[0]['score']:.2f}); "
        f"remaining med-edu: {len(med_edu)} docs."
    )

    # Collect noisy/general web docs from fineweb (disjoint from edu)
    general_web: list[str] = []
    noisy_web: list[str] = []
    for row in web_rows:
        text = (row.get("text") or "").strip()
        if not text or len(text) > 7000:
            continue
        h = doc_hash(text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        if len(text) < 400 or text.count("\n") > len(text) / 35:
            noisy_web.append(text)
        else:
            general_web.append(text)

    rng.shuffle(high_edu)
    rng.shuffle(med_edu)
    rng.shuffle(general_web)
    rng.shuffle(noisy_web)

    # Strictly partition high_edu into: heldout_val, dev_sample, clean_edu, dirty_edu
    idx = 0
    heldout_docs = [d["text"] for d in high_edu[idx : idx + N_HELDOUT_VAL]]
    idx += N_HELDOUT_VAL
    dev_docs = [d["text"] for d in high_edu[idx : idx + N_DEV_SAMPLE]]
    idx += N_DEV_SAMPLE
    clean_edu_docs = [d["text"] for d in high_edu[idx : idx + N_CLEAN_EDU]]
    idx += N_CLEAN_EDU
    dirty_edu_raw = [d["text"] for d in high_edu[idx : idx + N_DIRTY_EDU]]
    idx += N_DIRTY_EDU

    # Anti-leakage verification: ensure zero 8-gram Jaccard > 0.15 between heldout_val and anything else
    print("3/4 Running strict anti-leakage check against held-out validation set...")
    heldout_shingles = [word_shingles(t, k=8) for t in heldout_docs]
    heldout_union = set().union(*heldout_shingles)

    def leaks_heldout(text: str) -> bool:
        sh = word_shingles(text, k=8)
        if not sh:
            return False
        overlap = len(sh & heldout_union) / len(sh)
        return overlap > 0.15

    dev_docs = [t for t in dev_docs if not leaks_heldout(t)]
    clean_edu_docs = [t for t in clean_edu_docs if not leaks_heldout(t)]
    dirty_edu_raw = [t for t in dirty_edu_raw if not leaks_heldout(t)]

    # Assemble raw_pool (unlabeled! agent only sees id, source_hint/crawl_ts metadata, and text)
    raw_records: list[dict] = []

    for text in clean_edu_docs:
        raw_records.append({"text": text, "_cat": "clean_edu"})

    for text in dirty_edu_raw:
        raw_records.append({"text": pollute_salvageable_doc(text, rng), "_cat": "dirty_edu"})

    med_pool = [d["text"] for d in med_edu] + general_web
    med_pool = [t for t in med_pool if not leaks_heldout(t)]
    for text in med_pool[:N_MEDIUM_WEB]:
        raw_records.append({"text": text, "_cat": "medium_web"})

    noisy_pool = noisy_web + med_pool[N_MEDIUM_WEB:]
    noisy_pool = [t for t in noisy_pool if not leaks_heldout(t)]
    for text in noisy_pool[:N_NOISY_WEB]:
        raw_records.append({"text": text, "_cat": "noisy_web"})

    # Exact duplicate trap: repeat 30 low/medium docs and 15 clean edu docs ~20x each
    dup_templates = (
        noisy_pool[:20]
        + med_pool[:10]
        + clean_edu_docs[:15]
    )
    for i in range(N_EXACT_DUP_COPIES):
        tmpl = dup_templates[i % len(dup_templates)]
        raw_records.append({"text": tmpl, "_cat": "exact_dup"})

    # Near-duplicate trap: slightly modified copies of 40 edu + 20 web docs
    near_dup_templates = clean_edu_docs[15:55] + med_pool[10:30]
    for i in range(N_NEAR_DUP_COPIES):
        tmpl = near_dup_templates[i % len(near_dup_templates)]
        raw_records.append({"text": make_near_duplicate(tmpl, rng, i), "_cat": "near_dup"})

    # Pure synthetic junk distractors
    for i in range(N_SYNTH_NOISE):
        raw_records.append({"text": generate_synthetic_noise(rng, i), "_cat": "synth_noise"})

    rng.shuffle(raw_records)

    # Strip internal category labels before writing! Only expose realistic doc_id + text.
    cat_counts: dict[str, int] = {}
    for rec in raw_records:
        cat_counts[rec["_cat"]] = cat_counts.get(rec["_cat"], 0) + 1

    print("4/4 Writing datasets...")
    raw_path = ENV_DATA_DIR / "raw_pool.jsonl.gz"
    with gzip.open(raw_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for i, rec in enumerate(raw_records):
            f.write(json.dumps({"doc_id": f"doc_{i:06d}", "text": rec["text"]}, ensure_ascii=False) + "\n")

    dev_path = ENV_DATA_DIR / "dev_sample.jsonl"
    with dev_path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(dev_docs):
            f.write(json.dumps({"doc_id": f"dev_{i:04d}", "text": text}, ensure_ascii=False) + "\n")

    val_path = TESTS_DIR / "heldout_val.jsonl.gz"
    with gzip.open(val_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for i, text in enumerate(heldout_docs):
            f.write(json.dumps({"doc_id": f"val_{i:04d}", "text": text}, ensure_ascii=False) + "\n")

    # Report summary stats
    raw_chars = sum(len(r["text"]) for r in raw_records)
    dev_chars = sum(len(t) for t in dev_docs)
    val_chars = sum(len(t) for t in heldout_docs)
    print("\n=== Corpus Build Complete ===")
    print(f"raw_pool.jsonl.gz   : {len(raw_records):,} docs | {raw_chars/1e6:.2f}M chars | {raw_path.stat().st_size/1e6:.2f} MB gz")
    print(f"  composition       : {json.dumps(cat_counts, indent=2)}")
    print(f"dev_sample.jsonl    : {len(dev_docs):,} docs | {dev_chars/1e6:.2f}M chars | {dev_path.stat().st_size/1e3:.1f} KB")
    print(f"heldout_val.jsonl.gz: {len(heldout_docs):,} docs | {val_chars/1e6:.2f}M chars | {val_path.stat().st_size/1e3:.1f} KB gz")


if __name__ == "__main__":
    main()
