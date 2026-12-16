"""Step 2B: Training-only recurrent vocabularies, pretrained transformer tokenizers,
PyTorch Datasets/DataLoaders, and strict test-set isolation helpers.

Key guarantees:
- Recurrent vocabularies (for raw and preprocessed variants) are built strictly
  from the training split only.
- Pretrained BERT (`bert-base-uncased`) and RoBERTa (`roberta-base`) tokenizers
  apply padding, truncation, and attention masks consistently.
- `load_prepared_splits(..., include_test=False)` omits the test set by default
  so training, vocabulary building, hyperparameter selection, and checkpoint
  selection never touch test data.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.data_preparation import SEED

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1

TEXT_COLUMN_BY_VARIANT = {
    "raw": "text",
    "preprocessed": "preprocessed_text",
}

TRANSFORMER_MODELS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
}

_RAW_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[^\w\s]")


def get_text_column(variant: str) -> str:
    """Return DataFrame column name for a text variant ('raw' or 'preprocessed')."""
    if variant not in TEXT_COLUMN_BY_VARIANT:
        raise ValueError(
            f"Unknown variant '{variant}'. Expected one of {list(TEXT_COLUMN_BY_VARIANT)}."
        )
    return TEXT_COLUMN_BY_VARIANT[variant]


def load_prepared_splits(
    processed_dir: str | Path,
    include_test: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load prepared splits from disk.

    By default (`include_test=False`), ONLY `train` and `validation` are loaded
    to enforce test-set isolation during vocabulary fitting, training, and model
    selection. Pass `include_test=True` ONLY during final test evaluation.
    """
    processed_dir = Path(processed_dir)
    splits_to_load = ["train", "validation", "test"] if include_test else ["train", "validation"]
    result: dict[str, pd.DataFrame] = {}
    for sp in splits_to_load:
        path = processed_dir / f"{sp}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Prepared split not found: {path}")
        df = pd.read_csv(path, keep_default_na=False)
        df["label"] = df["label"].astype(int)
        result[sp] = df
    return result


def tokenize_recurrent(text: Any, variant: str) -> list[str]:
    """Tokenize text for recurrent models (RNN/LSTM).

    - ``raw``: preserves case, contractions, and standalone punctuation so raw-text
      models retain writing-style and formatting cues.
    - ``preprocessed``: whitespace split on already lowercased, punctuation-free,
      stopword-free, lemmatized text.
    """
    if text is None:
        return []
    s = str(text)
    if not s.strip():
        return []
    if variant == "raw":
        return _RAW_TOKEN_RE.findall(s)
    if variant == "preprocessed":
        return s.split()
    raise ValueError(f"Unsupported variant: {variant}")


class Vocabulary:
    """Word-level vocabulary built strictly from training data for RNN/LSTM models."""

    def __init__(
        self,
        token_to_id: dict[str, int],
        variant: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.token_to_id = dict(token_to_id)
        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        self.variant = variant
        self.metadata = metadata or {}

        if self.token_to_id.get(PAD_TOKEN) != PAD_ID or self.token_to_id.get(UNK_TOKEN) != UNK_ID:
            raise ValueError("Vocabulary must reserve <PAD>=0 and <UNK>=1.")

    def __len__(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def build(
        cls,
        train_texts: Iterable[Any],
        variant: str,
        min_freq: int = 2,
        max_size: int = 30_000,
    ) -> "Vocabulary":
        """Build vocabulary strictly from training texts."""
        counter: Counter[str] = Counter()
        total_tokens = 0
        for text in train_texts:
            toks = tokenize_recurrent(text, variant=variant)
            counter.update(toks)
            total_tokens += len(toks)

        eligible = [(tok, freq) for tok, freq in counter.items() if freq >= min_freq]
        # Deterministic ordering: descending frequency, then lexicographical
        eligible.sort(key=lambda item: (-item[1], item[0]))

        max_regular = max_size - 2  # reserve <PAD> and <UNK>
        kept = eligible[:max_regular]

        token_to_id = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        covered_tokens = 0
        for tok, freq in kept:
            token_to_id[tok] = len(token_to_id)
            covered_tokens += freq

        coverage_pct = (covered_tokens / total_tokens * 100.0) if total_tokens else 0.0
        metadata = {
            "variant": variant,
            "fit_split": "train",
            "min_freq": min_freq,
            "max_size": max_size,
            "vocab_size": len(token_to_id),
            "special_tokens": {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID},
            "total_train_tokens": int(total_tokens),
            "unique_train_tokens": int(len(counter)),
            "tokens_meeting_min_freq": int(len(eligible)),
            "train_token_coverage_pct": round(coverage_pct, 3),
        }
        return cls(token_to_id=token_to_id, variant=variant, metadata=metadata)

    def encode(
        self,
        text: Any,
        max_length: int = 256,
    ) -> tuple[list[int], list[int], int]:
        """Encode a single text into padded (input_ids, attention_mask, length)."""
        toks = tokenize_recurrent(text, variant=self.variant)[:max_length]
        if not toks:
            # Guarantee sequence length >= 1 so RNN pack_padded_sequence never fails
            ids = [UNK_ID]
        else:
            ids = [self.token_to_id.get(tok, UNK_ID) for tok in toks]

        length = len(ids)
        pad_len = max_length - length
        input_ids = ids + [PAD_ID] * pad_len
        attention_mask = [1] * length + [0] * pad_len
        return input_ids, attention_mask, length

    def compute_stats(self, texts: Iterable[Any], max_length: int = 256) -> dict[str, Any]:
        """Compute OOV rate and length/truncation statistics on a split (train/val only)."""
        total_toks = 0
        oov_toks = 0
        lengths: list[int] = []
        empty_docs = 0

        for text in texts:
            toks = tokenize_recurrent(text, variant=self.variant)
            n = len(toks)
            lengths.append(n)
            if n == 0:
                empty_docs += 1
            total_toks += n
            for tok in toks:
                if tok not in self.token_to_id:
                    oov_toks += 1

        arr = np.array(lengths, dtype=np.int64)
        return {
            "num_docs": int(len(arr)),
            "empty_docs": int(empty_docs),
            "total_tokens": int(total_toks),
            "oov_tokens": int(oov_toks),
            "oov_rate_pct": round((oov_toks / total_toks * 100.0) if total_toks else 0.0, 3),
            "mean_len": round(float(arr.mean()), 2),
            "p50_len": int(np.percentile(arr, 50)),
            "p90_len": int(np.percentile(arr, 90)),
            "p95_len": int(np.percentile(arr, 95)),
            "p99_len": int(np.percentile(arr, 99)),
            "max_len": int(arr.max()),
            f"truncated_at_{max_length}_pct": round(float((arr > max_length).mean() * 100.0), 2),
        }

    def save(self, path: str | Path) -> Path:
        """Save vocabulary and metadata as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant": self.variant,
            "metadata": self.metadata,
            "token_to_id": self.token_to_id,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """Load a saved vocabulary JSON file."""
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            token_to_id={k: int(v) for k, v in payload["token_to_id"].items()},
            variant=payload["variant"],
            metadata=payload.get("metadata", {}),
        )


def verify_vocabulary_train_only(
    vocab: Vocabulary,
    train_texts: Iterable[Any],
    test_texts: Iterable[Any],
    val_texts: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Assert that every non-special token in vocab came strictly from train_texts."""
    train_counts: Counter[str] = Counter()
    for t in train_texts:
        train_counts.update(tokenize_recurrent(t, variant=vocab.variant))

    test_tokens: set[str] = set()
    for t in test_texts:
        test_tokens.update(tokenize_recurrent(t, variant=vocab.variant))

    min_freq = int(vocab.metadata.get("min_freq", 1))
    vocab_regular = set(vocab.token_to_id.keys()) - {PAD_TOKEN, UNK_TOKEN}
    train_vocab_set = set(train_counts.keys())
    test_only_tokens = test_tokens - train_vocab_set

    leaked_test_only = vocab_regular & test_only_tokens
    below_min_freq = {tok for tok in vocab_regular if train_counts[tok] < min_freq}

    assert len(leaked_test_only) == 0, f"Test-only tokens found in vocab: {len(leaked_test_only)}"
    assert len(below_min_freq) == 0, f"Tokens below min_freq found in vocab: {len(below_min_freq)}"

    result: dict[str, Any] = {
        "passed": True,
        "vocab_size": len(vocab),
        "test_only_tokens_in_vocab": len(leaked_test_only),
        "tokens_below_min_freq_in_vocab": len(below_min_freq),
    }
    if val_texts is not None:
        val_tokens: set[str] = set()
        for t in val_texts:
            val_tokens.update(tokenize_recurrent(t, variant=vocab.variant))
        leaked_val_only = vocab_regular & (val_tokens - train_vocab_set)
        assert len(leaked_val_only) == 0, f"Val-only tokens found in vocab: {len(leaked_val_only)}"
        result["val_only_tokens_in_vocab"] = len(leaked_val_only)

    return result


class RecurrentTextDataset(Dataset):
    """PyTorch Dataset returning padded token IDs, attention mask, true length, and label."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | None,
        vocab: Vocabulary,
        max_length: int = 256,
    ) -> None:
        self.texts = list(texts)
        self.labels = None if labels is None else [float(y) for y in labels]
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        input_ids, attention_mask, length = self.vocab.encode(
            self.texts[idx], max_length=self.max_length
        )
        item = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def make_recurrent_dataloader(
    df: pd.DataFrame,
    vocab: Vocabulary,
    variant: str,
    max_length: int = 256,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = SEED,
    num_workers: int = 0,
) -> DataLoader:
    """Build a reproducible PyTorch DataLoader for RNN/LSTM models."""
    text_col = get_text_column(variant)
    dataset = RecurrentTextDataset(
        texts=df[text_col].tolist(),
        labels=df["label"].tolist() if "label" in df.columns else None,
        vocab=vocab,
        max_length=max_length,
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_transformer_tokenizer(model_key_or_name: str) -> PreTrainedTokenizerBase:
    """Load the pretrained tokenizer for BERT or RoBERTa."""
    model_name = TRANSFORMER_MODELS.get(model_key_or_name.lower(), model_key_or_name)
    return AutoTokenizer.from_pretrained(model_name)


def inspect_transformer_tokenization(
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    max_length: int = 256,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Measure subword sequence lengths & truncation rate (run on train/val ONLY)."""
    from transformers.utils import logging as hf_logging

    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    lengths: list[int] = []
    str_texts = [str(t) if str(t).strip() else "" for t in texts]
    try:
        for start in range(0, len(str_texts), batch_size):
            batch = str_texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
            )
            lengths.extend(len(ids) for ids in enc["input_ids"])
    finally:
        hf_logging.set_verbosity(prev_verbosity)

    arr = np.array(lengths, dtype=np.int64)
    return {
        "num_docs": int(len(arr)),
        "mean_subword_len": round(float(arr.mean()), 2),
        "p50_len": int(np.percentile(arr, 50)),
        "p90_len": int(np.percentile(arr, 90)),
        "p95_len": int(np.percentile(arr, 95)),
        "p99_len": int(np.percentile(arr, 99)),
        "max_len": int(arr.max()),
        f"truncated_at_{max_length}_pct": round(float((arr > max_length).mean() * 100.0), 2),
        "truncated_at_384_pct": round(float((arr > 384).mean() * 100.0), 2),
        "truncated_at_512_pct": round(float((arr > 512).mean() * 100.0), 2),
    }


class TransformerTextDataset(Dataset):
    """Lightweight dataset paired with TransformerCollator for dynamic padding."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | None = None,
    ) -> None:
        self.texts = [str(t) for t in texts]
        self.labels = None if labels is None else [float(y) for y in labels]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


class TransformerCollator:
    """Collate function applying pretrained tokenizer with padding, truncation, and attention masks."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        padding: bool | str = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=self.padding,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors="pt",
        )
        out = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }
        if "token_type_ids" in encoded:
            out["token_type_ids"] = encoded["token_type_ids"]
        if "label" in batch[0]:
            out["label"] = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        return out


def make_transformer_dataloader(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    variant: str,
    max_length: int = 256,
    batch_size: int = 16,
    shuffle: bool = False,
    padding: bool | str = True,
    seed: int = SEED,
    num_workers: int = 0,
) -> DataLoader:
    """Build a reproducible PyTorch DataLoader for BERT/RoBERTa models."""
    text_col = get_text_column(variant)
    dataset = TransformerTextDataset(
        texts=df[text_col].tolist(),
        labels=df["label"].tolist() if "label" in df.columns else None,
    )
    collator = TransformerCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        padding=padding,
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
