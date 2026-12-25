# DocTrace

A benchmark for retrieval in cloud-support RAG. It runs four retrieval pipelines on the Cloud subset of [IBM's MTRAG benchmark](https://github.com/IBM/mt-rag-benchmark) and measures what each added step buys over a BM25 baseline, and what it costs in latency.

The short version: **hybrid retrieval plus a cross-encoder reranker ranks best in the top 5. Plain dense retrieval is far faster and beats un-reranked hybrid on nDCG@5.**

## What is compared

| Run | What it does |
|---|---|
| `bm25` | BM25Okapi over lowercase alphanumeric tokens |
| `dense` | `BAAI/bge-small-en-v1.5` embeddings, exact cosine search |
| `hybrid_rrf` | Reciprocal Rank Fusion (k=60) of the BM25 top 100 and dense top 100, keeping 30 |
| `hybrid_rerank` | The same 30 passages reordered by `cross-encoder/ms-marco-MiniLM-L6-v2` |

The reranker only reorders. It cannot add or drop passages, so `hybrid_rrf` and `hybrid_rerank` always have the same Recall@30.

## Data

- Source: `IBM/mt-rag-benchmark`, Cloud subset, pinned at commit `e0970de1b1207c2a9506adf238e6e1a22037e38a`
- 72,442 passages (the full passage-level corpus)
- 188 queries from 26 conversations: 25 first turns and 163 follow-ups
- 494 positive relevance judgments, all matching a passage ID exactly

Each query is run in two forms:

- `lastturn`: the user's latest message as written
- `rewrite`: IBM's standalone rewrite of that message. These rewrites ship with the dataset; DocTrace does not rewrite queries itself.

## Metrics

- **Recall@k**: share of the relevant passages found in the top k
- **nDCG@k**: rewards putting relevant passages near the top of the top k
- **MRR@10**: one over the rank of the first relevant passage
- **p95 latency**: 95% of queries finished faster than this. Model loading, indexing and 3 warmup queries are excluded.

## Results

All 188 queries.

### Last turn

| Run | Recall@5 | Recall@30 | nDCG@5 | nDCG@10 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.206 | 0.394 | 0.189 | 0.212 | 0.242 | 89 | 199 |
| dense | 0.355 | **0.580** | 0.330 | 0.370 | 0.428 | **21** | **25** |
| hybrid_rrf | 0.345 | 0.572 | 0.311 | 0.340 | 0.392 | 116 | 220 |
| hybrid_rerank | **0.426** | 0.572 | **0.395** | **0.430** | **0.495** | 310 | 419 |

### IBM rewrite

| Run | Recall@5 | Recall@30 | nDCG@5 | nDCG@10 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.253 | 0.431 | 0.225 | 0.246 | 0.282 | 120 | 222 |
| dense | 0.353 | 0.604 | 0.327 | 0.374 | 0.423 | **21** | **24** |
| hybrid_rrf | 0.350 | **0.615** | 0.319 | 0.355 | 0.415 | 141 | 247 |
| hybrid_rerank | **0.446** | **0.615** | **0.401** | **0.436** | **0.481** | 337 | 456 |

### First turns vs follow-ups (nDCG@5)

| Run | First turn (n=25) | Follow-up, last turn (n=163) | Follow-up, rewrite (n=163) |
|---|---|---|---|
| bm25 | 0.236 | 0.182 | 0.223 |
| dense | 0.439 | 0.314 | 0.309 |
| hybrid_rrf | 0.514 | 0.280 | 0.289 |
| hybrid_rerank | **0.622** | **0.360** | **0.367** |

First-turn scores are the same in both query forms, so they get one column.

## What the numbers say

- **Dense is a big step over BM25.** nDCG@5 goes from 0.189 to 0.330 on last-turn queries.
- **Hybrid fusion alone is not a clear win.** It helps first turns (0.514 against 0.439 for dense) but hurts follow-ups (0.280 against 0.314). Overall its nDCG@5 is below dense in both query forms. It has slightly higher Recall@30 than dense only with rewrites.
- **Reranking is what improves the top 5.** It lifts hybrid nDCG@5 from 0.311 to 0.395 (last turn) and from 0.319 to 0.401 (rewrite).
- **Follow-ups are much harder than first turns.** Every run scores lower on them.
- **Rewrites help BM25 most.** Its nDCG@5 rises from 0.189 to 0.225, while dense stays about the same.
- **Latency is the price.** Reranked hybrid has a p95 of 419 to 456 ms, against about 25 ms for dense. The hybrid runs include BM25, which is slow here because `rank-bm25` is pure Python.

The first-turn group has only 25 queries, so treat differences within it with caution.

### Reranker, query by query (change in nDCG@5 against hybrid_rrf)

| Query form | Improved | Worse | Unchanged |
|---|---|---|---|
| Last turn | 73 | 28 | 87 |
| Rewrite | 74 | 32 | 82 |

It is not a free win. For "May I configure to work with different installations of Cloud Functions?" nDCG@5 went from 0.00 to 1.00. For the short query "CIS Kubernetes Benchmark" it fell from 0.77 to 0.00.

## Test machine and timings

- Apple M4, 16 GB, macOS, Python 3.12, PyTorch 2.16, sentence-transformers 6.3 (the code uses the MPS GPU when available)
- Dense search used the NumPy backend (see the FAISS note below)
- First-time corpus embedding took about 22 minutes; later runs load the cache
- BM25 indexing took about 3 seconds

An earlier BM25-only run on a 2-vCPU Linux machine is kept in `artifacts/bm25_*`. Its quality scores match the table above; its latency is higher (p95 332 and 355 ms).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
# Linux without a GPU only: pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

No paid API keys are needed.

## Usage

```bash
# Download the pinned dataset into data/raw/
python -m doctrace download

# Check counts, ID matches, checksums and conversation-level splits
python -m doctrace preflight

# Run all four pipelines on both query forms
python -m doctrace benchmark --modes lastturn rewrite

# Web demo comparing results before and after reranking
python -m doctrace demo --port 8000

# Offline tests
python -m pytest -v
```

**FAISS on macOS:** on the test machine, FAISS crashed with a segmentation fault. If that happens, add `--no-faiss` to `benchmark` or `demo`. It switches to exact NumPy search.

The demo shows retrieved passages only. It does not generate answers. It reports insufficient evidence when the top reranker score is below a threshold, but that threshold has not been evaluated.

## Output files

| File | Contents |
|---|---|
| `artifacts/metrics.csv` | Scores and latency per run, query form and turn type |
| `artifacts/per_query.csv` | Top 30 passage IDs and metrics for every query and run |
| `artifacts/manifest.json` | Models, settings, data checksums, hardware, reranker examples |

## Limitations

- One domain (Cloud) and 188 queries, so the results may not carry over elsewhere. No significance testing was done.
- The embedding cache is keyed on model name, passage count, and the first and last IDs. Delete `data/cache/` if passage text changes.
- The relevance labels measure retrieval, not answer quality or when to abstain.
