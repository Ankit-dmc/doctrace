"""Data loading, hashing, validation, and conversation-level splitting."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from doctrace.config import DATASET_FILES, HTTP_USER_AGENT


@dataclass(frozen=True)
class Passage:
    doc_id: str
    text: str
    title: str = ""
    url: str = ""

    @property
    def full_text(self) -> str:
        if self.title and self.title.strip():
            return f"{self.title.strip()}\n{self.text}"
        return self.text


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    raw_text: str
    conversation_id: str
    turn_number: int

    @property
    def is_first_turn(self) -> bool:
        return self.turn_number == 1


class DataValidationError(ValueError):
    """Raised when corpus/query/qrel validation fails."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_query_id(query_id: str) -> Tuple[str, int]:
    """Split IBM MTRAG query ID into (conversation_id, turn_number).

    Example: 'd5b1e735a040853ed361a3dfde1b8ef0<::>1' -> ('d5b1e735...', 1)
    """
    if "<::>" not in query_id:
        raise DataValidationError(
            f"Query ID {query_id!r} does not contain '<::>' separator."
        )
    conv_id, turn_str = query_id.split("<::>", 1)
    try:
        turn_num = int(turn_str)
    except ValueError as exc:
        raise DataValidationError(
            f"Query ID {query_id!r} has non-integer turn suffix {turn_str!r}."
        ) from exc
    return conv_id, turn_num


def strip_role_prefix(text: str) -> str:
    """Strip the '|user|: ' speaker tag from every line of an IBM MTRAG query."""
    return re.sub(r"(?m)^\|user\|:\s*", "", text.strip())


def download_dataset(data_dir: Path, force: bool = False) -> Dict[str, str]:
    """Download the pinned IBM MTRAG Cloud subset into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    checksums: Dict[str, str] = {}
    for filename, url in DATASET_FILES.items():
        dest = data_dir / filename
        if dest.exists() and not force:
            checksums[filename] = sha256_file(dest)
            continue
        req = urllib.request.Request(url, headers={"User-Agent": HTTP_USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
        checksums[filename] = sha256_file(dest)
    return checksums


def load_corpus(corpus_path: Path) -> List[Passage]:
    """Load passages from a .jsonl or .jsonl.zip file in order, rejecting duplicates."""
    seen: set[str] = set()
    passages: List[Passage] = []

    def _consume(stream) -> None:
        for line_no, raw_line in enumerate(stream, start=1):
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = str(obj.get("_id", obj.get("id", "")))
            if not doc_id:
                raise DataValidationError(f"Corpus line {line_no} missing '_id'/'id'.")
            if doc_id in seen:
                raise DataValidationError(f"Duplicate corpus passage ID: {doc_id!r}.")
            seen.add(doc_id)
            passages.append(
                Passage(
                    doc_id=doc_id,
                    text=str(obj.get("text", "")),
                    title=str(obj.get("title", "") or ""),
                    url=str(obj.get("url", "") or ""),
                )
            )

    if corpus_path.suffix == ".zip":
        with zipfile.ZipFile(corpus_path) as zf:
            jsonl_members = [
                n
                for n in zf.namelist()
                if n.endswith(".jsonl") and not n.startswith("__MACOSX")
            ]
            if len(jsonl_members) != 1:
                raise DataValidationError(
                    f"Expected 1 .jsonl inside {corpus_path}, found {jsonl_members}."
                )
            with zf.open(jsonl_members[0]) as f:
                _consume(f)
    else:
        with open(corpus_path, "r", encoding="utf-8") as f:
            _consume(f)

    return passages


def load_queries(queries_path: Path) -> List[Query]:
    """Load BEIR-format queries JSONL, rejecting duplicate IDs."""
    seen: set[str] = set()
    queries: List[Query] = []
    with open(queries_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = str(obj["_id"])
            if qid in seen:
                raise DataValidationError(f"Duplicate query ID at line {line_no}: {qid!r}.")
            seen.add(qid)
            raw_text = str(obj["text"])
            conv_id, turn_num = parse_query_id(qid)
            queries.append(
                Query(
                    query_id=qid,
                    text=strip_role_prefix(raw_text),
                    raw_text=raw_text,
                    conversation_id=conv_id,
                    turn_number=turn_num,
                )
            )
    return queries


def load_qrels(qrels_path: Path) -> Dict[str, Dict[str, int]]:
    """Load BEIR TSV qrels into {query_id: {corpus_id: int_score}}."""
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise DataValidationError(
                f"Qrels {qrels_path} missing required columns {sorted(required)}; "
                f"got {reader.fieldnames}."
            )
        for row in reader:
            qid = str(row["query-id"]).strip()
            did = str(row["corpus-id"]).strip()
            score = int(row["score"])
            qrels.setdefault(qid, {})[did] = score
    return qrels


def validate_dataset(
    passages: Sequence[Passage],
    queries: Sequence[Query],
    qrels: Mapping[str, Mapping[str, int]],
    strict: bool = True,
) -> Dict[str, object]:
    """Validate that every scored query has qrels and every relevant doc ID exists.

    Does NOT silently drop rows or strip ID suffixes.
    """
    corpus_ids = {p.doc_id for p in passages}
    query_ids = {q.query_id for q in queries}
    qrel_query_ids = set(qrels.keys())

    queries_without_qrels = sorted(query_ids - qrel_query_ids)
    qrels_without_queries = sorted(qrel_query_ids - query_ids)

    total_pos = 0
    missing_doc_ids: List[Tuple[str, str]] = []
    queries_without_pos: List[str] = []

    for qid in sorted(qrel_query_ids):
        doc_scores = qrels[qid]
        pos_docs = [did for did, s in doc_scores.items() if s > 0]
        if not pos_docs:
            queries_without_pos.append(qid)
        for did in pos_docs:
            total_pos += 1
            if did not in corpus_ids:
                missing_doc_ids.append((qid, did))

    errors: List[str] = []
    if queries_without_qrels:
        errors.append(
            f"{len(queries_without_qrels)} queries lack qrels entries "
            f"(sample: {queries_without_qrels[:3]})."
        )
    if qrels_without_queries:
        errors.append(
            f"{len(qrels_without_queries)} qrel query IDs missing from queries file "
            f"(sample: {qrels_without_queries[:3]})."
        )
    if queries_without_pos:
        errors.append(
            f"{len(queries_without_pos)} queries have no positive judgments "
            f"(sample: {queries_without_pos[:3]})."
        )
    if missing_doc_ids:
        errors.append(
            f"{len(missing_doc_ids)} positive qrel corpus IDs do not exist in corpus "
            f"(sample: {missing_doc_ids[:5]})."
        )

    if strict and errors:
        raise DataValidationError("Dataset validation failed: " + " | ".join(errors))

    convs = sorted({q.conversation_id for q in queries})
    first_turns = sum(1 for q in queries if q.is_first_turn)
    follow_ups = len(queries) - first_turns
    return {
        "corpus_passages": len(passages),
        "queries": len(queries),
        "conversations": len(convs),
        "first_turns": first_turns,
        "follow_ups": follow_ups,
        "qrel_queries": len(qrel_query_ids),
        "positive_judgments": total_pos,
        "queries_without_qrels": queries_without_qrels,
        "qrels_without_queries": qrels_without_queries,
        "queries_without_positive": queries_without_pos,
        "missing_doc_ids": missing_doc_ids,
        "valid": len(errors) == 0,
    }


def split_by_conversation(
    queries: Sequence[Query],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Query], List[Query]]:
    """Split queries deterministically by conversation ID prefix before '<::>'.

    Guarantees no conversation spans both train and validation splits.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    conv_ids = sorted({q.conversation_id for q in queries})
    if len(conv_ids) < 2:
        raise ValueError("Need at least 2 conversations to split.")

    # Deterministic hash ordering keyed by (seed, conv_id)
    ordered = sorted(
        conv_ids,
        key=lambda cid: hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).hexdigest(),
    )
    n_val = max(1, round(len(ordered) * val_fraction))
    n_val = min(n_val, len(ordered) - 1)
    val_convs = set(ordered[:n_val])

    train = [q for q in queries if q.conversation_id not in val_convs]
    val = [q for q in queries if q.conversation_id in val_convs]
    return train, val
