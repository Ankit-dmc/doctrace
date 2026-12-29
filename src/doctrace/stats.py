"""Confidence intervals and paired tests on nDCG@5, resampling whole conversations.

Queries from one conversation are related, so the conversation is the unit, not the query.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

METRIC = "ndcg_at_5"
N_RESAMPLES = 20_000
SEED = 42

# (run_a, run_b): each row reports a minus b on the same queries
RUN_PAIRS = (
    ("dense", "bm25"),
    ("hybrid_rrf", "dense"),
    ("hybrid_rerank", "hybrid_rrf"),
    ("hybrid_rerank", "dense"),
)
# Query forms compared with the same run, on follow-ups (first turns are identical)
MODE_PAIRS = (("history", "lastturn"), ("history", "rewrite"))

Scores = Dict[str, Tuple[str, float]]  # query_id -> (conversation_id, score)


def _by_conversation(values: Sequence[Tuple[str, float]]) -> Tuple[np.ndarray, np.ndarray]:
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for conv, value in values:
        sums[conv] = sums.get(conv, 0.0) + value
        counts[conv] = counts.get(conv, 0) + 1
    keys = sorted(sums)
    return np.array([sums[k] for k in keys]), np.array([counts[k] for k in keys])


def bootstrap_ci(values: Sequence[Tuple[str, float]]) -> Tuple[float, float, float]:
    """Mean over queries with a 95% interval from resampling conversations."""
    sums, counts = _by_conversation(values)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sums), size=(N_RESAMPLES, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def sign_flip_p(diffs: Sequence[Tuple[str, float]]) -> float:
    """Two-sided paired randomization test, flipping the sign of whole conversations."""
    sums, _ = _by_conversation(diffs)
    rng = np.random.default_rng(SEED)
    signs = rng.choice((-1.0, 1.0), size=(N_RESAMPLES, len(sums)))
    hits = int(np.sum(np.abs(signs @ sums) >= abs(sums.sum()) - 1e-12))
    return (hits + 1) / (N_RESAMPLES + 1)


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def load_scores(paths: Sequence[Path]) -> Dict[Tuple[str, str, str], Scores]:
    """Read per_query.csv files into {(query_mode, run, turn_type): Scores}."""
    out: Dict[Tuple[str, str, str], Scores] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for split in ("all", row["turn_type"]):
                    key = (row["query_mode"], row["run"], split)
                    out.setdefault(key, {})[row["query_id"]] = (
                        row["conversation_id"],
                        float(row[METRIC]),
                    )
    return out


def _paired(a: Scores, b: Scores) -> List[Tuple[str, float]]:
    if a.keys() != b.keys():
        raise ValueError("Paired comparison needs the same query IDs on both sides.")
    return [(a[q][0], a[q][1] - b[q][1]) for q in sorted(a)]


def run_stats(per_query_paths: Sequence[Path], artifacts_dir: Path) -> None:
    scores = load_scores(per_query_paths)
    modes = sorted({mode for mode, _, _ in scores})

    interval_rows = []
    for (mode, run, split), s in sorted(scores.items()):
        mean, low, high = bootstrap_ci(list(s.values()))
        interval_rows.append([mode, run, split, len(s), mean, low, high])

    comparisons = [
        (f"{a} - {b}", mode, split, scores[mode, a, split], scores[mode, b, split])
        for mode in modes
        for split in ("all", "first_turn", "follow_up")
        for a, b in RUN_PAIRS
    ]
    for a, b in MODE_PAIRS:
        if a in modes and b in modes:
            for run in sorted({r for _, r, _ in scores}):
                comparisons.append(
                    (f"{a} - {b}", run, "follow_up",
                     scores[a, run, "follow_up"], scores[b, run, "follow_up"])
                )

    test_rows = []
    for name, where, split, sa, sb in comparisons:
        diffs = _paired(sa, sb)
        test_rows.append(
            [name, where, split, len(diffs), *bootstrap_ci(diffs), sign_flip_p(diffs)]
        )
    for row, adjusted in zip(test_rows, holm([r[-1] for r in test_rows])):
        row.append(adjusted)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs = (
        ("intervals.csv", ["query_mode", "run", "split", "n_queries",
                           METRIC, "ci_low", "ci_high"], interval_rows),
        ("significance.csv", ["comparison", "mode_or_run", "split", "n_queries",
                              "diff", "ci_low", "ci_high", "p", "p_holm"], test_rows),
    )
    for filename, header, rows in outputs:
        with open(artifacts_dir / filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(
                [[f"{v:.6f}" if isinstance(v, float) else v for v in r] for r in rows]
            )
        print(f"Wrote {artifacts_dir / filename} ({len(rows)} rows)")
