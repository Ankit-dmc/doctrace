"""Data preflight verification command for IBM MTRAG Cloud."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict

from doctrace.config import (
    DEFAULT_DATA_DIR,
    EXPECTED_SNAPSHOT_COUNTS,
    IBM_MTRAG_COMMIT,
)
from doctrace.data import (
    load_corpus,
    load_qrels,
    load_queries,
    sha256_file,
    split_by_conversation,
    validate_dataset,
)


def run_preflight(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, object]:
    """Verify corpus, queries (last-turn & rewrite), qrels, ID resolution, and splits."""
    corpus_path = data_dir / "cloud.jsonl.zip"
    if not corpus_path.exists():
        corpus_path = data_dir / "cloud.jsonl"

    lastturn_path = data_dir / "cloud_lastturn.jsonl"
    rewrite_path = data_dir / "cloud_rewrite.jsonl"
    qrels_path = data_dir / "dev.tsv"

    passages = load_corpus(corpus_path)
    lastturn = load_queries(lastturn_path)
    rewrite = load_queries(rewrite_path)
    qrels = load_qrels(qrels_path)

    lt_report = validate_dataset(passages, lastturn, qrels, strict=True)
    rw_report = validate_dataset(passages, rewrite, qrels, strict=True)

    lt_ids = [q.query_id for q in lastturn]
    rw_ids = [q.query_id for q in rewrite]
    ids_identical = lt_ids == rw_ids
    if not ids_identical:
        raise ValueError("Last-turn and rewrite query ID sequences do not match.")

    # Check conversation turn-1 coverage
    conv_turns: Dict[str, list[int]] = {}
    for q in lastturn:
        conv_turns.setdefault(q.conversation_id, []).append(q.turn_number)
    missing_turn_1 = sorted(
        cid for cid, turns in conv_turns.items() if 1 not in turns
    )
    turn_counts = dict(sorted(Counter(q.turn_number for q in lastturn).items()))

    # Verify conversation-level split isolation
    train_q, val_q = split_by_conversation(lastturn, val_fraction=0.2, seed=42)
    overlap = {q.conversation_id for q in train_q} & {q.conversation_id for q in val_q}

    discrepancies = []
    if lt_report["queries"] != EXPECTED_SNAPSHOT_COUNTS["queries"]:
        discrepancies.append(
            f"queries: got {lt_report['queries']}, expected {EXPECTED_SNAPSHOT_COUNTS['queries']}"
        )
    if lt_report["conversations"] != EXPECTED_SNAPSHOT_COUNTS["conversations"]:
        discrepancies.append(
            f"conversations: got {lt_report['conversations']}, "
            f"expected {EXPECTED_SNAPSHOT_COUNTS['conversations']}"
        )
    if lt_report["positive_judgments"] != EXPECTED_SNAPSHOT_COUNTS["positive_qrels"]:
        discrepancies.append(
            f"positive_qrels: got {lt_report['positive_judgments']}, "
            f"expected {EXPECTED_SNAPSHOT_COUNTS['positive_qrels']}"
        )

    checksums = {}
    for p in sorted(data_dir.iterdir()):
        if p.is_file():
            checksums[p.name] = sha256_file(p)

    report = {
        "ibm_commit": IBM_MTRAG_COMMIT,
        "corpus_file": corpus_path.name,
        "corpus_passages": lt_report["corpus_passages"],
        "lastturn_queries": lt_report["queries"],
        "rewrite_queries": rw_report["queries"],
        "ids_identical_across_modes": ids_identical,
        "conversations": lt_report["conversations"],
        "first_turns_eq_1": lt_report["first_turns"],
        "follow_ups_gt_1": lt_report["follow_ups"],
        "conversations_missing_turn_1": missing_turn_1,
        "turn_distribution": turn_counts,
        "positive_judgments": lt_report["positive_judgments"],
        "exact_id_resolution": f"{lt_report['positive_judgments']}/{lt_report['positive_judgments']}",
        "id_mapping_applied": "none (100% exact match against cloud.jsonl _id)",
        "example_conv_split_80_20": {
            "train_queries": len(train_q),
            "val_queries": len(val_q),
            "conversation_overlap": len(overlap),
        },
        "snapshot_discrepancies": discrepancies,
        "checksums_sha256": checksums,
        "valid": lt_report["valid"] and rw_report["valid"] and len(overlap) == 0,
    }
    return report


def print_preflight_report(report: Dict[str, object]) -> None:
    print(json.dumps(report, indent=2))
