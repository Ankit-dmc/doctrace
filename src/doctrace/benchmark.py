"""End-to-end DocTrace benchmark runner exporting metrics.csv, per_query.csv, and manifest.json."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from doctrace import __version__
from doctrace.config import (
    BM25_CANDIDATE_K,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DENSE_CANDIDATE_K,
    DENSE_MODEL_NAME,
    DENSE_QUERY_INSTRUCTION,
    FINAL_TOP_K,
    HYBRID_TOP_K,
    IBM_MTRAG_COMMIT,
    RERANKER_MODEL_NAME,
    RRF_K,
)
from doctrace.data import (
    Passage,
    Query,
    load_corpus,
    load_qrels,
    load_queries,
    sha256_file,
    validate_dataset,
)
from doctrace.metrics import score_ranking, summarize_scores
from doctrace.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    rrf_fuse,
)


def _hardware_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
    }
    try:
        import os

        info["cpu_count"] = os.cpu_count()
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        pass
    try:
        import sentence_transformers

        info["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return info


def _find_rerank_examples(
    per_query_rows: Sequence[Dict[str, object]],
    query_mode: str,
) -> Dict[str, object]:
    """Find a real nDCG@5 improvement and real regression caused by reranking."""
    hybrid = {
        r["query_id"]: r
        for r in per_query_rows
        if r["query_mode"] == query_mode and r["run"] == "hybrid_rrf"
    }
    rerank = {
        r["query_id"]: r
        for r in per_query_rows
        if r["query_mode"] == query_mode and r["run"] == "hybrid_rerank"
    }
    deltas = []
    for qid in sorted(hybrid):
        h = hybrid[qid]
        rr = rerank[qid]
        delta_ndcg5 = float(rr["ndcg_at_5"]) - float(h["ndcg_at_5"])
        delta_r30 = float(rr["recall_at_30"]) - float(h["recall_at_30"])
        if abs(delta_r30) > 1e-12:
            raise RuntimeError(
                f"Rerank invariant violated on {qid}: Recall@30 changed by {delta_r30}."
            )
        deltas.append(
            {
                "query_id": qid,
                "turn_type": h["turn_type"],
                "query_text": h["query_text"],
                "hybrid_ndcg_at_5": round(float(h["ndcg_at_5"]), 4),
                "rerank_ndcg_at_5": round(float(rr["ndcg_at_5"]), 4),
                "delta_ndcg_at_5": round(delta_ndcg5, 4),
                "recall_at_30": round(float(rr["recall_at_30"]), 4),
                "hybrid_top5": str(h["ranked_ids_top30"]).split("|")[:5],
                "rerank_top5": str(rr["ranked_ids_top30"]).split("|")[:5],
            }
        )
    improvements = [d for d in deltas if d["delta_ndcg_at_5"] > 0]
    regressions = [d for d in deltas if d["delta_ndcg_at_5"] < 0]
    improvements.sort(key=lambda d: (-d["delta_ndcg_at_5"], d["query_id"]))
    regressions.sort(key=lambda d: (d["delta_ndcg_at_5"], d["query_id"]))
    return {
        "n_improved": len(improvements),
        "n_regressed": len(regressions),
        "n_unchanged": len(deltas) - len(improvements) - len(regressions),
        "best_improvement": improvements[0] if improvements else None,
        "worst_regression": regressions[0] if regressions else None,
    }


def run_benchmark(
    data_dir: Path = DEFAULT_DATA_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    query_modes: Sequence[str] = ("lastturn", "rewrite"),
    use_faiss: bool = True,
    warmup_queries: int = 3,
    dense_batch_size: int = 128,
    rerank_batch_size: int = 32,
) -> Dict[str, object]:
    """Run all 4 retrieval pipelines across requested query modes and write outputs."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = data_dir / "cloud.jsonl.zip"
    if not corpus_path.exists():
        corpus_path = data_dir / "cloud.jsonl"
    qrels_path = data_dir / "dev.tsv"

    print(f"[1/4] Loading corpus from {corpus_path}...")
    passages = load_corpus(corpus_path)
    passage_map = {p.doc_id: p for p in passages}
    qrels = load_qrels(qrels_path)
    print(f"      Loaded {len(passages):,} passages and {len(qrels)} qrel queries.")

    mode_queries: Dict[str, List[Query]] = {}
    for mode in query_modes:
        qp = data_dir / f"cloud_{mode}.jsonl"
        qs = load_queries(qp)
        validate_dataset(passages, qs, qrels, strict=True)
        mode_queries[mode] = qs
        print(f"      Validated mode={mode}: {len(qs)} queries.")

    print("[2/4] Building BM25 index...")
    bm25 = BM25Retriever(passages)
    print(f"      BM25 indexed in {bm25.index_time_s:.2f}s.")

    print(f"[3/4] Loading dense model ({DENSE_MODEL_NAME}) and encoding/caching corpus...")
    dense = DenseRetriever(
        passages,
        model_name=DENSE_MODEL_NAME,
        query_instruction=DENSE_QUERY_INSTRUCTION,
        cache_dir=cache_dir,
        batch_size=dense_batch_size,
        use_faiss=use_faiss,
    )
    print(
        f"      Dense ready: load={dense.model_load_time_s:.2f}s, "
        f"index={dense.index_time_s:.2f}s, backend={dense.backend}, "
        f"cache_hit={dense.used_cache}."
    )

    print(f"[4/4] Loading reranker ({RERANKER_MODEL_NAME})...")
    reranker = CrossEncoderReranker(
        model_name=RERANKER_MODEL_NAME,
        batch_size=rerank_batch_size,
    )
    print(f"      Reranker loaded in {reranker.model_load_time_s:.2f}s.")

    # Warmup (excluded from measured query latency)
    warm_qs = mode_queries[query_modes[0]][:warmup_queries]
    for wq in warm_qs:
        b = bm25.search(wq.text, BM25_CANDIDATE_K)
        d = dense.search(wq.text, DENSE_CANDIDATE_K)
        h = rrf_fuse([b, d], k=RRF_K, top_n=HYBRID_TOP_K)
        reranker.rerank(wq.text, h, passage_map)

    per_query_rows: List[Dict[str, object]] = []
    metrics_rows: List[Dict[str, object]] = []
    rerank_examples: Dict[str, object] = {}

    for mode in query_modes:
        queries = mode_queries[mode]
        print(f"\n=== Running benchmark mode: {mode} ({len(queries)} queries) ===")
        run_buffers: Dict[str, List[Dict[str, object]]] = {
            "bm25": [],
            "dense": [],
            "hybrid_rrf": [],
            "hybrid_rerank": [],
        }

        for idx, q in enumerate(queries, start=1):
            rel = qrels[q.query_id]
            turn_type = "first_turn" if q.is_first_turn else "follow_up"

            t0 = time.perf_counter()
            bm25_cands = bm25.search(q.text, BM25_CANDIDATE_K)
            t_bm25_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            dense_cands = dense.search(q.text, DENSE_CANDIDATE_K)
            t_dense_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            hybrid_top30 = rrf_fuse([bm25_cands, dense_cands], k=RRF_K, top_n=HYBRID_TOP_K)
            t_fuse_ms = (time.perf_counter() - t2) * 1000.0
            t_hybrid_ms = t_bm25_ms + t_dense_ms + t_fuse_ms

            t3 = time.perf_counter()
            reranked_top30 = reranker.rerank(q.text, hybrid_top30, passage_map)
            t_rerank_only_ms = (time.perf_counter() - t3) * 1000.0
            t_rerank_total_ms = t_hybrid_ms + t_rerank_only_ms

            # Enforce Recall@30 invariant explicitly
            if {d for d, _ in hybrid_top30} != {d for d, _ in reranked_top30}:
                raise RuntimeError(f"Candidate set mismatch on {q.query_id}!")

            runs_data = {
                "bm25": (bm25_cands[:HYBRID_TOP_K], t_bm25_ms),
                "dense": (dense_cands[:HYBRID_TOP_K], t_dense_ms),
                "hybrid_rrf": (hybrid_top30, t_hybrid_ms),
                "hybrid_rerank": (reranked_top30, t_rerank_total_ms),
            }

            for run_name, (ranked_pairs, lat_ms) in runs_data.items():
                ranked_ids = [did for did, _ in ranked_pairs]
                sc = score_ranking(ranked_ids, rel)
                row = {
                    "query_mode": mode,
                    "run": run_name,
                    "query_id": q.query_id,
                    "conversation_id": q.conversation_id,
                    "turn_number": q.turn_number,
                    "turn_type": turn_type,
                    "query_text": q.text,
                    "latency_ms": round(lat_ms, 3),
                    **{k: round(v, 6) for k, v in sc.items()},
                    "ranked_ids_top30": "|".join(ranked_ids),
                }
                per_query_rows.append(row)
                run_buffers[run_name].append({**sc, "latency_ms": lat_ms})

            if idx % 25 == 0 or idx == len(queries):
                print(f"  [{mode}] {idx}/{len(queries)} queries processed...")

        # Summarize overall + first_turn vs follow_up
        for run_name in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
            buf = run_buffers[run_name]
            all_sum = summarize_scores(buf)
            metrics_rows.append(
                {
                    "query_mode": mode,
                    "query_source_note": (
                        "last_turn"
                        if mode == "lastturn"
                        else "IBM_supplied_rewrite_benchmark_input"
                    ),
                    "run": run_name,
                    "split": "all",
                    **all_sum,
                }
            )
            for split_name, is_first in (("first_turn", True), ("follow_up", False)):
                sub = [
                    b
                    for q, b in zip(queries, buf)
                    if q.is_first_turn == is_first
                ]
                metrics_rows.append(
                    {
                        "query_mode": mode,
                        "query_source_note": (
                            "last_turn"
                            if mode == "lastturn"
                            else "IBM_supplied_rewrite_benchmark_input"
                        ),
                        "run": run_name,
                        "split": split_name,
                        **summarize_scores(sub),
                    }
                )
            print(
                f"  {mode}/{run_name:14s}  R@30={all_sum['recall_at_30']:.4f}  "
                f"nDCG@5={all_sum['ndcg_at_5']:.4f}  "
                f"p95={all_sum['latency_p95_ms']:.1f}ms"
            )

        rerank_examples[mode] = _find_rerank_examples(per_query_rows, mode)

    # Write metrics.csv
    metrics_path = artifacts_dir / "metrics.csv"
    metrics_fields = [
        "query_mode",
        "query_source_note",
        "run",
        "split",
        "n_queries",
        "recall_at_5",
        "recall_at_30",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr_at_10",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metrics_fields)
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow(
                {
                    k: (f"{row[k]:.6f}" if isinstance(row[k], float) else row[k])
                    for k in metrics_fields
                }
            )

    # Write per_query.csv
    per_query_path = artifacts_dir / "per_query.csv"
    pq_fields = [
        "query_mode",
        "run",
        "query_id",
        "conversation_id",
        "turn_number",
        "turn_type",
        "query_text",
        "latency_ms",
        "recall_at_5",
        "recall_at_30",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr_at_10",
        "ranked_ids_top30",
    ]
    with open(per_query_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pq_fields)
        writer.writeheader()
        writer.writerows(per_query_rows)

    # Write manifest.json
    checksums = {
        p.name: sha256_file(p) for p in sorted(data_dir.iterdir()) if p.is_file()
    }
    manifest = {
        "doctrace_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "IBM/mt-rag-benchmark (Cloud subset, full passage corpus)",
            "commit": IBM_MTRAG_COMMIT,
            "corpus_passages": len(passages),
            "checksums_sha256": checksums,
        },
        "models": {
            "dense": DENSE_MODEL_NAME,
            "dense_query_instruction": DENSE_QUERY_INSTRUCTION,
            "dense_backend": dense.backend,
            "reranker": RERANKER_MODEL_NAME,
        },
        "settings": {
            "bm25_candidate_k": BM25_CANDIDATE_K,
            "dense_candidate_k": DENSE_CANDIDATE_K,
            "rrf_k": RRF_K,
            "hybrid_top_k": HYBRID_TOP_K,
            "final_top_k": FINAL_TOP_K,
            "warmup_queries_excluded": warmup_queries,
            "query_modes": list(query_modes),
            "tie_breaking": "(-score, doc_id ascending)",
        },
        "startup_and_indexing_times_s": {
            "bm25_index_s": round(bm25.index_time_s, 3),
            "dense_model_load_s": round(dense.model_load_time_s, 3),
            "dense_index_or_cache_load_s": round(dense.index_time_s, 3),
            "dense_used_cache": dense.used_cache,
            "reranker_model_load_s": round(reranker.model_load_time_s, 3),
        },
        "hardware": _hardware_info(),
        "rerank_examples": rerank_examples,
        "notes": [
            "Supplied rewrites (cloud_rewrite.jsonl) are benchmark inputs, NOT a live query-rewriting feature.",
            "Cloud retrieval labels do not measure abstention accuracy.",
            "Warm query latency excludes model loading, corpus encoding, index building, and warmup queries.",
        ],
    }
    manifest_path = artifacts_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nExported:\n  {metrics_path}\n  {per_query_path}\n  {manifest_path}")
    return manifest
