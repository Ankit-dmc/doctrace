"""Pinned dataset, model, and evaluation configuration for DocTrace."""

from pathlib import Path

IBM_MTRAG_REPO = "https://github.com/IBM/mt-rag-benchmark"
IBM_MTRAG_COMMIT = "e0970de1b1207c2a9506adf238e6e1a22037e38a"
IBM_MTRAG_RAW_BASE = (
    f"https://raw.githubusercontent.com/IBM/mt-rag-benchmark/{IBM_MTRAG_COMMIT}"
)

DATASET_FILES = {
    "cloud.jsonl.zip": f"{IBM_MTRAG_RAW_BASE}/corpora/passage_level/cloud.jsonl.zip",
    "cloud_lastturn.jsonl": f"{IBM_MTRAG_RAW_BASE}/mtrag-human/retrieval_tasks/cloud/cloud_lastturn.jsonl",
    "cloud_rewrite.jsonl": f"{IBM_MTRAG_RAW_BASE}/mtrag-human/retrieval_tasks/cloud/cloud_rewrite.jsonl",
    "cloud_questions.jsonl": f"{IBM_MTRAG_RAW_BASE}/mtrag-human/retrieval_tasks/cloud/cloud_questions.jsonl",
    "dev.tsv": f"{IBM_MTRAG_RAW_BASE}/mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv",
}

EXPECTED_SNAPSHOT_COUNTS = {
    "queries": 188,
    "conversations": 26,
    "positive_qrels": 494,
}

# Models
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Retrieval settings
BM25_CANDIDATE_K = 100
DENSE_CANDIDATE_K = 100
RRF_K = 60
HYBRID_TOP_K = 30
FINAL_TOP_K = 5

# Demo abstention threshold (ms-marco-MiniLM-L6-v2 raw logit).
# NOTE: Cloud retrieval labels do NOT measure abstention accuracy.
DEFAULT_MIN_RERANK_SCORE = -2.0

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# User-Agent for HTTP downloads
HTTP_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
