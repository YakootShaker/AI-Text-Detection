"""Step 1: HC3 dataset download, filtering, inspection, and leak-free stratified splitting.

Implements the dataset preparation requirements:
- Load the official English HC3 dataset (Hello-SimpleAI/HC3).
- Keep one nonempty Human answer (label=0) and one nonempty ChatGPT answer (label=1)
  per eligible question.
- Group duplicate questions and duplicate answers via Union-Find so duplicates
  never leak across splits.
- Split by question into 70% train / 10% validation / 20% test, stratified by source,
  with a fixed random seed, and save split IDs and metadata.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
HF_DATASET_REPO = "Hello-SimpleAI/HC3"
HF_DATASET_FILENAME = "all.jsonl"

LABEL_HUMAN = 0
LABEL_AI = 1
LABEL_NAMES = {LABEL_HUMAN: "Human", LABEL_AI: "AI"}
SPLIT_ORDER = ["train", "validation", "test"]

_WORD_RE = re.compile(r"\b[\w']+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_INVALID_STRINGS = {"nan", "none", "null"}


def download_hc3(raw_path: str | Path, force: bool = False) -> Path:
    """Download the English HC3 dataset (all.jsonl) from Hugging Face Hub."""
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists() and raw_path.stat().st_size > 0 and not force:
        return raw_path

    cached_file = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=HF_DATASET_FILENAME,
        repo_type="dataset",
    )
    shutil.copyfile(cached_file, raw_path)
    return raw_path


def _first_nonempty_str(value: Any) -> str | None:
    """Return the first nonempty, non-placeholder string from a value or sequence."""
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if text and text.lower() not in _INVALID_STRINGS:
            return text
    return None


def normalize_for_dedup(text: str) -> str:
    """Normalize whitespace and case for duplicate question/answer detection."""
    return _WHITESPACE_RE.sub(" ", text.strip()).lower()


def _count_sentences(text: str) -> int:
    """Estimate sentence count cleanly without requiring external tokenizer downloads."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return max(len(parts), 1) if text.strip() else 0


def load_and_filter_hc3(raw_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load English HC3 JSONL and keep 1 Human (0) + 1 ChatGPT (1) answer per eligible question."""
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"HC3 raw file not found at: {raw_path}")

    records: list[dict[str, Any]] = []
    total_raw = 0
    skip_reasons = defaultdict(int)

    with raw_path.open("r", encoding="utf-8") as f:
        for raw_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            total_raw += 1
            row = json.loads(line)

            question = _first_nonempty_str(row.get("question"))
            human_ans = _first_nonempty_str(row.get("human_answers"))
            ai_ans = _first_nonempty_str(row.get("chatgpt_answers"))
            source = _first_nonempty_str(row.get("source")) or "unknown"

            if question is None:
                skip_reasons["missing_question"] += 1
                continue
            if human_ans is None and ai_ans is None:
                skip_reasons["missing_both_answers"] += 1
                continue
            if human_ans is None:
                skip_reasons["missing_human_answer"] += 1
                continue
            if ai_ans is None:
                skip_reasons["missing_ai_answer"] += 1
                continue

            question_id = f"q_{raw_index:05d}"

            for label, answer_text in ((LABEL_HUMAN, human_ans), (LABEL_AI, ai_ans)):
                records.append(
                    {
                        "question_id": question_id,
                        "raw_index": raw_index,
                        "source": source,
                        "question": question,
                        "text": answer_text,
                        "label": label,
                        "label_name": LABEL_NAMES[label],
                        "char_count": len(answer_text),
                        "word_count": len(_WORD_RE.findall(answer_text)),
                        "sentence_count": _count_sentences(answer_text),
                    }
                )

    df = pd.DataFrame(records)
    eligible_questions = df["question_id"].nunique()
    skipped_total = total_raw - eligible_questions

    load_stats = {
        "dataset_repo": HF_DATASET_REPO,
        "dataset_file": HF_DATASET_FILENAME,
        "total_raw_questions": total_raw,
        "eligible_questions": int(eligible_questions),
        "skipped_questions": int(skipped_total),
        "skip_reasons": dict(skip_reasons),
        "total_samples": int(len(df)),
        "human_samples": int((df["label"] == LABEL_HUMAN).sum()),
        "ai_samples": int((df["label"] == LABEL_AI).sum()),
    }
    return df, load_stats


class _UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def assign_duplicate_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group questions sharing duplicate questions or duplicate answers into one group_id.

    Uses Union-Find over question_ids where two question_ids are linked whenever:
    - their normalized questions match, OR
    - any of their normalized answers (Human or AI) match.

    Because each question_id already contains both its Human and AI answers, keeping
    each group_id inside one split prevents question-pair, duplicate-question, and
    duplicate-answer leakage simultaneously.
    """
    df = df.copy()
    qids = df["question_id"].unique().tolist()
    qid_to_idx = {qid: i for i, qid in enumerate(qids)}
    uf = _UnionFind(len(qids))

    question_seen: dict[str, int] = {}
    answer_seen: dict[str, int] = {}

    q_df = df.drop_duplicates("question_id")[["question_id", "question"]]
    for qid, q_text in zip(q_df["question_id"], q_df["question"]):
        idx = qid_to_idx[qid]
        norm_q = normalize_for_dedup(q_text)
        if norm_q in question_seen:
            uf.union(idx, question_seen[norm_q])
        else:
            question_seen[norm_q] = idx

    for qid, ans_text in zip(df["question_id"], df["text"]):
        idx = qid_to_idx[qid]
        norm_a = normalize_for_dedup(ans_text)
        if norm_a in answer_seen:
            uf.union(idx, answer_seen[norm_a])
        else:
            answer_seen[norm_a] = idx

    # Assign contiguous deterministic group IDs ordered by first appearance
    root_to_gid: dict[int, int] = {}
    qid_to_gid: dict[str, int] = {}
    for i, qid in enumerate(qids):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        qid_to_gid[qid] = root_to_gid[root]

    df["group_id"] = df["question_id"].map(qid_to_gid)

    # Compute duplicate diagnostics
    q_unique = df.drop_duplicates("question_id").copy()
    q_unique["norm_q"] = q_unique["question"].map(normalize_for_dedup)
    norm_answers = df["text"].map(normalize_for_dedup)

    group_sizes = q_unique.groupby("group_id").size()
    multi_groups = group_sizes[group_sizes > 1]
    cross_source_groups = (
        q_unique.groupby("group_id")["source"].nunique().gt(1).sum()
    )

    dup_stats = {
        "unique_question_ids": int(len(qids)),
        "unique_duplicate_groups": int(len(group_sizes)),
        "multi_question_groups": int(len(multi_groups)),
        "questions_in_duplicate_groups": int(multi_groups.sum()),
        "max_group_size_questions": int(group_sizes.max()),
        "cross_source_groups": int(cross_source_groups),
        "exact_duplicate_question_rows": int(
            q_unique["question"].duplicated(keep=False).sum()
        ),
        "normalized_duplicate_question_rows": int(
            q_unique["norm_q"].duplicated(keep=False).sum()
        ),
        "exact_duplicate_answer_rows": int(df["text"].duplicated(keep=False).sum()),
        "normalized_duplicate_answer_rows": int(
            norm_answers.duplicated(keep=False).sum()
        ),
    }
    return df, dup_stats


def split_dataset_stratified_grouped(
    df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Split dataset into 70% train / 10% validation / 20% test stratified by source.

    Uses StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed) at the
    question level grouped by duplicate-connected group_id:
    - 7 folds -> train (70%)
    - 1 fold  -> validation (10%)
    - 2 folds -> test (20%)
    """
    if "group_id" not in df.columns:
        raise ValueError("group_id column missing. Run assign_duplicate_groups first.")

    df = df.copy()
    q_df = (
        df.drop_duplicates("question_id")[["question_id", "group_id", "source"]]
        .reset_index(drop=True)
    )

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold_ids = np.full(len(q_df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(q_df, y=q_df["source"], groups=q_df["group_id"])
    ):
        fold_ids[val_idx] = fold_idx

    if (fold_ids < 0).any():
        raise RuntimeError("Some questions were not assigned to any fold.")

    fold_to_split = {
        **{f: "train" for f in range(0, 7)},
        7: "validation",
        8: "test",
        9: "test",
    }
    q_df["split"] = pd.Series(fold_ids).map(fold_to_split)

    qid_to_split = dict(zip(q_df["question_id"], q_df["split"]))
    df["split"] = df["question_id"].map(qid_to_split)

    df["split"] = pd.Categorical(df["split"], categories=SPLIT_ORDER, ordered=True)
    df = df.sort_values(["split", "raw_index", "label"]).reset_index(drop=True)
    df["split"] = df["split"].astype(str)

    split_summary: dict[str, Any] = {"seed": seed, "splits": {}}
    total_samples = len(df)
    total_questions = df["question_id"].nunique()

    for sp in SPLIT_ORDER:
        sub = df[df["split"] == sp]
        n_q = int(sub["question_id"].nunique())
        n_s = int(len(sub))
        split_summary["splits"][sp] = {
            "questions": n_q,
            "question_pct": round(n_q / total_questions * 100, 2),
            "samples": n_s,
            "sample_pct": round(n_s / total_samples * 100, 2),
            "human_samples": int((sub["label"] == LABEL_HUMAN).sum()),
            "ai_samples": int((sub["label"] == LABEL_AI).sum()),
            "source_question_counts": {
                k: int(v)
                for k, v in sub.drop_duplicates("question_id")["source"]
                .value_counts()
                .sort_index()
                .items()
            },
        }

    return df, split_summary


def verify_splits(df: pd.DataFrame) -> dict[str, Any]:
    """Run strict integrity and zero-leakage assertions on the split dataset."""
    # 1. Nonempty strings and valid labels
    assert df["text"].notna().all() and df["text"].str.strip().ne("").all()
    assert df["question"].notna().all() and df["question"].str.strip().ne("").all()
    assert set(df["label"].unique()) == {LABEL_HUMAN, LABEL_AI}

    # 2. Every question_id has exactly 1 Human (0) and 1 AI (1) in a single split
    q_check = df.groupby("question_id").agg(
        rows=("label", "size"),
        n_labels=("label", "nunique"),
        n_splits=("split", "nunique"),
    )
    assert (q_check["rows"] == 2).all(), "Each question_id must have 2 rows."
    assert (q_check["n_labels"] == 2).all(), "Each question_id must have labels 0 and 1."
    assert (q_check["n_splits"] == 1).all(), "A question_id spans multiple splits."

    # 3. Exact 50/50 balance in every split
    for sp in SPLIT_ORDER:
        sub = df[df["split"] == sp]
        assert (sub["label"] == LABEL_HUMAN).sum() == (sub["label"] == LABEL_AI).sum()

    # 4. Zero leakage across splits for group_id, exact/norm questions, exact/norm answers
    norm_q = df["question"].map(normalize_for_dedup)
    norm_a = df["text"].map(normalize_for_dedup)

    sets_by_split: dict[str, dict[str, set[Any]]] = {}
    for sp in SPLIT_ORDER:
        mask = df["split"] == sp
        sets_by_split[sp] = {
            "question_id": set(df.loc[mask, "question_id"]),
            "group_id": set(df.loc[mask, "group_id"]),
            "exact_question": set(df.loc[mask, "question"]),
            "norm_question": set(norm_q.loc[mask]),
            "exact_answer": set(df.loc[mask, "text"]),
            "norm_answer": set(norm_a.loc[mask]),
        }

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    overlaps: dict[str, dict[str, int]] = {}
    for a, b in pairs:
        pair_key = f"{a}_vs_{b}"
        overlaps[pair_key] = {}
        for field in sets_by_split[a]:
            n_ov = len(sets_by_split[a][field] & sets_by_split[b][field])
            overlaps[pair_key][field] = n_ov
            assert n_ov == 0, f"Leakage detected in {field} between {a} and {b}: {n_ov}"

    return {"passed": True, "cross_split_overlaps": overlaps}


def compute_length_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics (including p95 and p99) of text lengths by class."""
    percentiles = [0.25, 0.50, 0.75, 0.95, 0.99]
    frames = []
    for metric in ("word_count", "char_count", "sentence_count"):
        overall = df[metric].describe(percentiles=percentiles)
        overall.name = ("Overall", metric)
        frames.append(overall)
        for cls_name in ("Human", "AI"):
            sub = df.loc[df["label_name"] == cls_name, metric].describe(
                percentiles=percentiles
            )
            sub.name = (cls_name, metric)
            frames.append(sub)

    result = pd.DataFrame(frames).round(2)
    result.index = pd.MultiIndex.from_tuples(result.index, names=["Class", "Metric"])
    return result


def save_splits_and_ids(
    df: pd.DataFrame,
    splits_dir: str | Path,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Save split_ids.csv, split_metadata.json, and train/validation/test CSVs."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Save canonical question-level split IDs
    split_ids_df = (
        df.drop_duplicates("question_id")[
            ["question_id", "raw_index", "group_id", "source", "split"]
        ]
        .sort_values(["split", "raw_index"])
        .reset_index(drop=True)
    )
    split_ids_path = splits_dir / "split_ids.csv"
    split_ids_df.to_csv(split_ids_path, index=False)

    # Save metadata JSON
    metadata_path = splits_dir / "split_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save split CSVs
    cols = [
        "question_id",
        "raw_index",
        "group_id",
        "source",
        "question",
        "text",
        "label",
        "label_name",
        "split",
        "char_count",
        "word_count",
        "sentence_count",
    ]
    saved_paths: dict[str, Path] = {
        "split_ids": split_ids_path,
        "metadata": metadata_path,
    }
    for sp in SPLIT_ORDER:
        sp_path = splits_dir / f"{sp}.csv"
        df.loc[df["split"] == sp, cols].to_csv(sp_path, index=False)
        saved_paths[sp] = sp_path

    return saved_paths
