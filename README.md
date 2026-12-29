# DocTrace

A benchmark for retrieval in cloud-support RAG. It runs four retrieval pipelines on the Cloud subset of [IBM's MTRAG benchmark](https://github.com/IBM/mt-rag-benchmark) and measures what each added step buys over a BM25 baseline, and what it costs in latency.

The short version: **hybrid retrieval plus a cross-encoder reranker scores highest in the top 5, and the reranker's gain over plain hybrid holds up statistically. Plain dense retrieval is far faster, and no real difference shows between it and un-reranked hybrid.**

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

Each query is run in three forms:

- `lastturn`: the user's latest message as written
- `rewrite`: IBM's standalone rewrite of that message. These rewrites ship with the dataset; DocTrace does not rewrite queries itself.
- `history`: every user turn so far, without the assistant's answers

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

## How sure can we be?

The 188 queries come from only 26 conversations, and queries in one conversation are related. So both the intervals and the tests resample whole conversations, not single queries (20,000 resamples, seed 42). The interval is a percentile bootstrap. The p-value is a paired sign-flip test, and the adjusted p-value applies the Holm correction across all 44 comparisons.

nDCG@5 over all queries, with 95% intervals:

| Run | Last turn | IBM rewrite |
|---|---|---|
| bm25 | 0.189 (0.134 to 0.248) | 0.225 (0.161 to 0.295) |
| dense | 0.330 (0.258 to 0.406) | 0.327 (0.259 to 0.398) |
| hybrid_rrf | 0.311 (0.247 to 0.382) | 0.319 (0.257 to 0.386) |
| hybrid_rerank | 0.395 (0.329 to 0.466) | 0.401 (0.334 to 0.473) |

Paired differences in nDCG@5 over all queries:

| Comparison | Query form | Difference (95% interval) | p | Holm p |
|---|---|---|---|---|
| dense - bm25 | last turn | +0.141 (0.083 to 0.196) | 0.0004 | 0.013 |
| dense - bm25 | rewrite | +0.102 (0.039 to 0.161) | 0.005 | 0.17 |
| hybrid_rrf - dense | last turn | -0.020 (-0.059 to 0.023) | 0.38 | 1.00 |
| hybrid_rrf - dense | rewrite | -0.008 (-0.042 to 0.029) | 0.67 | 1.00 |
| hybrid_rerank - hybrid_rrf | last turn | +0.084 (0.056 to 0.115) | 0.00005 | 0.002 |
| hybrid_rerank - hybrid_rrf | rewrite | +0.082 (0.048 to 0.119) | 0.0002 | 0.008 |
| hybrid_rerank - dense | last turn | +0.065 (0.024 to 0.110) | 0.006 | 0.18 |
| hybrid_rerank - dense | rewrite | +0.075 (0.025 to 0.131) | 0.008 | 0.23 |

The intervals in the first table overlap a lot; use the paired table to compare runs. The first and follow-up splits are in `artifacts/significance.csv`.

## Does adding the conversation history help?

No, not by simply pasting it into the query. The `history` mode searches with every user turn so far, without the assistant's answers. These are the 163 follow-ups, scored by nDCG@5:

| Run | Last turn | IBM rewrite | All user turns | All turns minus last turn (95% interval) | Holm p |
|---|---|---|---|---|---|
| bm25 | 0.182 | 0.223 | 0.108 | -0.075 (-0.130 to -0.019) | 0.42 |
| dense | 0.314 | 0.309 | 0.150 | -0.163 (-0.268 to -0.060) | 0.18 |
| hybrid_rrf | 0.280 | 0.289 | 0.146 | -0.134 (-0.216 to -0.054) | 0.13 |
| hybrid_rerank | 0.360 | 0.367 | 0.121 | -0.239 (-0.314 to -0.164) | 0.002 |

Every run scores lower with the full history than with the last turn alone or with IBM's rewrite. After the correction, the drop against the last turn holds up only for the reranked run, though all four intervals exclude zero. That run also has the largest drop and ends up slightly below plain hybrid. A likely reason is that earlier topics drown out the current question, but that was not tested. So follow-ups need real query rewriting, or at least a smarter choice of which earlier turns to keep.

Longer queries also cost time: in the `history` run, p95 was 892 ms for BM25 and 1123 ms for reranked hybrid. It was run separately from the other two modes, so compare latencies with care.

## What the numbers say

- **Reranking helps the top 5.** It lifts hybrid nDCG@5 by about 0.08 on last-turn and rewritten queries, and this survives the correction. With the full history pasted in, the gain disappears.
- **Dense beats BM25.** The gap is clear on last-turn queries and weaker with rewrites, where it does not survive the correction.
- **Hybrid fusion alone shows no real difference from dense.** It is higher on first turns and lower on follow-ups, but neither gap can be told apart from chance.
- **Reranked hybrid against dense is likely but not settled.** It scores higher and its interval excludes zero, but it does not survive the correction over 44 comparisons.
- **Follow-ups score lower than first turns in every run.**
- **Rewrites raise BM25 the most**, from 0.189 to 0.225. Dense stays about the same.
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
python -m doctrace benchmark --modes history --artifacts-dir artifacts/history

# Web demo comparing results before and after reranking
python -m doctrace demo --port 8000

# Confidence intervals and paired tests from the saved results
python -m doctrace stats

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
| `artifacts/history/` | The same three files for the `history` query form |
| `artifacts/intervals.csv` | nDCG@5 with 95% intervals |
| `artifacts/significance.csv` | Paired differences with intervals and p-values |
| `artifacts/manifest.json` | Models, settings, data checksums, hardware, reranker examples |

## Limitations

- One domain (Cloud) and 188 queries, so the results may not carry over elsewhere. Significance was tested on nDCG@5 only.
- The embedding cache is keyed on model name, passage count, and the first and last IDs. Delete `data/cache/` if passage text changes.
- The relevance labels measure retrieval, not answer quality or when to abstain.
