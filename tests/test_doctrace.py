"""Offline acceptance tests for DocTrace."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from doctrace.data import (
    DataValidationError,
    Passage,
    load_corpus,
    load_qrels,
    load_queries,
    split_by_conversation,
    strip_role_prefix,
    validate_dataset,
)
from doctrace.metrics import (
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    score_ranking,
    sort_scored_docs,
)
from doctrace.retrievers import CrossEncoderReranker, rrf_fuse
from doctrace.stats import bootstrap_ci, holm, sign_flip_p

FIXTURES = Path(__file__).parent / "fixtures"


def test_offline_fixture_validates_cleanly():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    queries = load_queries(FIXTURES / "mini_queries.jsonl")
    qrels = load_qrels(FIXTURES / "mini_qrels.tsv")
    report = validate_dataset(corpus, queries, qrels, strict=True)
    assert report["valid"] is True
    assert report["corpus_passages"] == 6
    assert report["queries"] == 5
    assert report["conversations"] == 4
    assert report["positive_judgments"] == 6


def test_known_ranking_metrics():
    relevant = {"doc_01": 1, "doc_03": 1}
    # Hit at rank 2 and rank 4
    ranked = ["doc_02", "doc_01", "doc_04", "doc_03", "doc_05"]

    assert recall_at_k(ranked, relevant, 1) == pytest.approx(0.0)
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, 5) == pytest.approx(1.0)

    expected_dcg = 1.0 / math.log2(2 + 1) + 1.0 / math.log2(4 + 1)
    expected_idcg = 1.0 / math.log2(1 + 1) + 1.0 / math.log2(2 + 1)
    assert ndcg_at_k(ranked, relevant, 5) == pytest.approx(expected_dcg / expected_idcg)
    assert mrr_at_k(ranked, relevant, 10) == pytest.approx(0.5)


def test_deterministic_tie_handling():
    tied = [("doc_b", 1.0), ("doc_a", 1.0), ("doc_c", 2.0), ("doc_d", 1.0)]
    ordered_1 = sort_scored_docs(tied)
    ordered_2 = sort_scored_docs(list(reversed(tied)))
    expected = [("doc_c", 2.0), ("doc_a", 1.0), ("doc_b", 1.0), ("doc_d", 1.0)]
    assert ordered_1 == expected
    assert ordered_2 == expected

    # RRF tie breaking across symmetric inputs must also be deterministic
    fused_a = rrf_fuse([[("p2", 1.0), ("p1", 0.5)], [("p1", 1.0), ("p2", 0.5)]], k=60, top_n=2)
    fused_b = rrf_fuse([[("p1", 1.0), ("p2", 0.5)], [("p2", 1.0), ("p1", 0.5)]], k=60, top_n=2)
    assert fused_a == fused_b
    assert [doc_id for doc_id, _ in fused_a] == ["p1", "p2"]


def test_missing_id_validation_fails_without_stripping_suffix():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    queries = load_queries(FIXTURES / "mini_queries.jsonl")
    qrels = load_qrels(FIXTURES / "mini_qrels.tsv")
    # Inject a suffixed ID that does NOT exist in corpus; must NOT silently strip suffix
    qrels["convA<::>1"]["doc_01-0-100"] = 1
    with pytest.raises(DataValidationError, match="do not exist in corpus"):
        validate_dataset(corpus, queries, qrels, strict=True)


def test_missing_qrel_for_query_fails():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    queries = load_queries(FIXTURES / "mini_queries.jsonl")
    qrels = load_qrels(FIXTURES / "mini_qrels.tsv")
    del qrels["convD<::>1"]
    with pytest.raises(DataValidationError, match="lack qrels entries"):
        validate_dataset(corpus, queries, qrels, strict=True)


def test_conversation_split_isolation():
    queries = load_queries(FIXTURES / "mini_queries.jsonl")
    train_a, val_a = split_by_conversation(queries, val_fraction=0.25, seed=42)
    train_b, val_b = split_by_conversation(queries, val_fraction=0.25, seed=42)

    # Deterministic
    assert [q.query_id for q in train_a] == [q.query_id for q in train_b]
    assert [q.query_id for q in val_a] == [q.query_id for q in val_b]

    # Zero conversation overlap
    train_convs = {q.conversation_id for q in train_a}
    val_convs = {q.conversation_id for q in val_a}
    assert train_convs.isdisjoint(val_convs)
    assert len(train_a) + len(val_a) == len(queries)

    # Both turns of convA stay together
    conv_a_in_train = sum(1 for q in train_a if q.conversation_id == "convA")
    conv_a_in_val = sum(1 for q in val_a if q.conversation_id == "convA")
    assert {conv_a_in_train, conv_a_in_val} == {0, 2}


def test_rerank_key_invariant_recall30_unchanged_ndcg5_changes():
    # 30 fixed candidate IDs; two relevant passages initially at ranks 12 and 25
    candidate_ids = [f"p_{i:02d}" for i in range(1, 31)]
    relevant = {"p_12": 1, "p_25": 1}
    pre_scores = score_ranking(candidate_ids, relevant)

    # Simulate reranker reordering the exact same 30 IDs (promoting p_12 and p_25 to top 2)
    class _StubModel:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            return [
                10.0 if ("p_12" in doc_text or "p_25" in doc_text) else 0.0
                for _, doc_text in pairs
            ]

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = _StubModel()
    reranker.batch_size = 32

    passage_map = {did: Passage(doc_id=did, text=f"text for {did}") for did in candidate_ids}
    pre_candidates = [(did, float(31 - i)) for i, did in enumerate(candidate_ids)]
    post_candidates = reranker.rerank("query", pre_candidates, passage_map)
    post_ids = [did for did, _ in post_candidates]
    post_scores = score_ranking(post_ids, relevant)

    assert set(post_ids) == set(candidate_ids)
    assert len(post_ids) == 30
    assert pre_scores["recall_at_30"] == pytest.approx(post_scores["recall_at_30"])
    assert pre_scores["recall_at_30"] == pytest.approx(1.0)
    assert post_scores["ndcg_at_5"] > pre_scores["ndcg_at_5"]
    assert post_scores["ndcg_at_5"] == pytest.approx(1.0)
    assert pre_scores["ndcg_at_5"] == pytest.approx(0.0)


def test_history_query_loses_every_speaker_tag():
    assert strip_role_prefix("|user|: first?\n|user|: and then?") == "first?\nand then?"


def test_stats_resample_conversations():
    same = [(f"c{i}", 0.5) for i in range(10)]
    assert bootstrap_ci(same) == (0.5, 0.5, 0.5)
    assert sign_flip_p([(c, 0.0) for c, _ in same]) == 1.0
    assert sign_flip_p(same) < 0.01
    # ten queries from one conversation are one piece of evidence, not ten
    assert sign_flip_p([("c0", 0.5)] * 10) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
