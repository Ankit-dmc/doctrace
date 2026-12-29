"""Command-line interface for DocTrace."""

from __future__ import annotations

import argparse
from pathlib import Path

from doctrace.benchmark import run_benchmark
from doctrace.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
)
from doctrace.data import download_dataset
from doctrace.preflight import print_preflight_report, run_preflight
from doctrace.stats import run_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="doctrace",
        description="DocTrace: reproducible cloud-support RAG evaluation toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download pinned IBM MTRAG Cloud subset.")
    p_dl.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_dl.add_argument("--force", action="store_true")

    p_pf = sub.add_parser("preflight", help="Run dataset preflight validation checks.")
    p_pf.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_bm = sub.add_parser(
        "benchmark", help="Run BM25, Dense, Hybrid RRF, and Cross-Encoder Rerank."
    )
    p_bm.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_bm.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_bm.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    p_bm.add_argument(
        "--modes",
        nargs="+",
        default=["lastturn", "rewrite"],
        choices=["lastturn", "rewrite", "history"],
    )
    p_bm.add_argument("--no-faiss", action="store_true")
    p_bm.add_argument("--warmup", type=int, default=3)

    p_st = sub.add_parser("stats", help="Confidence intervals and paired tests.")
    p_st.add_argument(
        "--per-query",
        nargs="+",
        type=Path,
        default=[
            p
            for p in (
                DEFAULT_ARTIFACTS_DIR / "per_query.csv",
                DEFAULT_ARTIFACTS_DIR / "history" / "per_query.csv",
            )
            if p.exists()
        ],
    )
    p_st.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)

    p_dm = sub.add_parser("demo", help="Launch minimal FastAPI pre/post-rerank demo.")
    p_dm.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_dm.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_dm.add_argument("--host", default="127.0.0.1")
    p_dm.add_argument("--port", type=int, default=8000)
    p_dm.add_argument("--no-faiss", action="store_true")

    args = parser.parse_args()
    if args.command == "download":
        checksums = download_dataset(args.data_dir, force=args.force)
        for name, sha in checksums.items():
            print(f"{sha}  {args.data_dir / name}")
    elif args.command == "preflight":
        report = run_preflight(args.data_dir)
        print_preflight_report(report)
        if not report["valid"]:
            raise SystemExit(1)
    elif args.command == "benchmark":
        run_benchmark(
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            artifacts_dir=args.artifacts_dir,
            query_modes=args.modes,
            use_faiss=not args.no_faiss,
            warmup_queries=args.warmup,
        )
    elif args.command == "stats":
        run_stats(args.per_query, args.artifacts_dir)
    elif args.command == "demo":
        import uvicorn

        from doctrace.rag_demo import create_app

        app = create_app(
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            use_faiss=not args.no_faiss,
        )
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
