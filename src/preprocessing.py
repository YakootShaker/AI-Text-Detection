"""Step 2A: Consistent NLTK text preprocessing for dual-version datasets.

Produces two aligned text versions for every split (train, validation, test):
- ``text``: original unmodified text (preserves casing, punctuation, stopwords, style cues)
- ``preprocessed_text``: lowercased, punctuation removed, English stopwords removed,
  and POS-aware WordNet lemmatized using NLTK.

Preprocessing is strictly stateless and applied identically across all splits so
there is zero information leakage between train, validation, and test.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import nltk
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tag import PerceptronTagger

from src.data_preparation import SPLIT_ORDER

_LITERAL_ESCAPE_RE = re.compile(r"\\[nrt]")
_CONTRACTION_PATTERNS = (
    (re.compile(r"\bca\s*n['’]t\b"), "can not"),
    (re.compile(r"\bwo\s*n['’]t\b"), "will not"),
    (re.compile(r"\bsha\s*n['’]t\b"), "shall not"),
    (re.compile(r"(?:\s+|(?<=[a-z]))n['’]t\b"), " not"),
)
_PUNCT_RE = re.compile(r"[^\w\s]|_")
_NLTK_RESOURCES = (
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
)


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora/taggers if not already cached locally."""
    for resource_path, package_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def _penn_to_wordnet_pos(penn_tag: str) -> str:
    """Map Penn Treebank POS tag to WordNet POS tag for accurate lemmatization."""
    prefix = penn_tag[0] if penn_tag else "N"
    if prefix == "J":
        return wordnet.ADJ
    if prefix == "V":
        return wordnet.VERB
    if prefix == "R":
        return wordnet.ADV
    return wordnet.NOUN


class NLTKPreprocessor:
    """Fast, deterministic NLTK preprocessor (lowercase, strip punct/stopwords, lemmatize)."""

    def __init__(self) -> None:
        ensure_nltk_resources()
        self.stop_words: set[str] = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        # Instantiate PerceptronTagger once instead of reloading per document
        self.tagger = PerceptronTagger()
        self._lemma_cache: dict[tuple[str, str], str] = {}

    def _lemmatize(self, token: str, wn_pos: str) -> str:
        key = (token, wn_pos)
        cached = self._lemma_cache.get(key)
        if cached is not None:
            return cached
        lemma = self.lemmatizer.lemmatize(token, wn_pos)
        self._lemma_cache[key] = lemma
        return lemma

    def preprocess_text(self, text: Any) -> str:
        """Apply lowercasing, punctuation removal, stopword removal, and lemmatization."""
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return ""

        lowered = str(text).lower()
        # Normalize literal escaped whitespace (\n, \r, \t) and negative contractions
        # (including Penn-Treebank pre-tokenized forms like "do n't", "ca n't", "wo n't")
        # before stripping punctuation so fragments like "n", "ca", "wo", or "n<word>" don't leak.
        normalized = _LITERAL_ESCAPE_RE.sub(" ", lowered)
        for pattern, repl in _CONTRACTION_PATTERNS:
            normalized = pattern.sub(repl, normalized)
        no_punct = _PUNCT_RE.sub(" ", normalized)
        tokens = nltk.word_tokenize(no_punct)
        if not tokens:
            return ""

        tagged = self.tagger.tag(tokens)
        cleaned: list[str] = []
        for token, penn_tag in tagged:
            if token in self.stop_words:
                continue
            wn_pos = _penn_to_wordnet_pos(penn_tag)
            lemma = self._lemmatize(token, wn_pos)
            if lemma and lemma not in self.stop_words:
                cleaned.append(lemma)

        return " ".join(cleaned)

    def preprocess_corpus(self, texts: Iterable[Any]) -> list[str]:
        """Preprocess an iterable of documents identically."""
        return [self.preprocess_text(t) for t in texts]


def prepare_dual_text_splits(
    splits_dir: str | Path,
    processed_dir: str | Path,
    force: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Create dual-version (raw + NLTK preprocessed) CSVs for train, validation, and test.

    Preserves the exact fixed splits and row order from Step 1 without dropping rows
    so raw-text and preprocessed-text experiments evaluate on identical sample sets.
    If processed files already exist and `force=False`, loads them directly.
    """
    splits_dir = Path(splits_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary_path = processed_dir / "preprocessing_summary.json"

    if (
        not force
        and summary_path.is_file()
        and all((processed_dir / f"{sp}.csv").is_file() for sp in SPLIT_ORDER)
    ):
        prepared_dfs = {
            sp: pd.read_csv(processed_dir / f"{sp}.csv", keep_default_na=False)
            for sp in SPLIT_ORDER
        }
        for df in prepared_dfs.values():
            df["label"] = df["label"].astype(int)
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        return prepared_dfs, summary

    preprocessor = NLTKPreprocessor()
    prepared_dfs: dict[str, pd.DataFrame] = {}
    summary: dict[str, Any] = {
        "pipeline": [
            "lowercase",
            "normalize_literal_escapes_and_negative_contractions",
            "remove_punctuation",
            "nltk_word_tokenize",
            "remove_nltk_english_stopwords",
            "pos_aware_wordnet_lemmatization",
        ],
        "splits": {},
    }

    for sp in SPLIT_ORDER:
        src_path = splits_dir / f"{sp}.csv"
        if not src_path.is_file():
            raise FileNotFoundError(f"Step 1 split not found: {src_path}")

        df = pd.read_csv(src_path, keep_default_na=False)
        df["label"] = df["label"].astype(int)
        df["word_count"] = df["word_count"].astype(int)
        df["preprocessed_text"] = preprocessor.preprocess_corpus(df["text"].tolist())
        df["preprocessed_char_count"] = df["preprocessed_text"].str.len()
        df["preprocessed_word_count"] = (
            df["preprocessed_text"].str.split().str.len().astype(int)
        )
        df["word_reduction_pct"] = (
            (1.0 - df["preprocessed_word_count"] / df["word_count"].clip(lower=1)) * 100.0
        ).round(2)

        out_path = processed_dir / f"{sp}.csv"
        df.to_csv(out_path, index=False)
        prepared_dfs[sp] = df

        empty_count = int((df["preprocessed_word_count"] == 0).sum())
        split_info: dict[str, Any] = {
            "rows": int(len(df)),
            "empty_after_preprocessing": empty_count,
        }
        # Only record detailed length analytics for train/validation to keep test untouched
        if sp != "test":
            split_info.update(
                {
                    "mean_raw_words": round(float(df["word_count"].mean()), 2),
                    "mean_preprocessed_words": round(
                        float(df["preprocessed_word_count"].mean()), 2
                    ),
                    "mean_word_reduction_pct": round(
                        float(df["word_reduction_pct"].mean()), 2
                    ),
                }
            )
        summary["splits"][sp] = split_info

    summary_path = processed_dir / "preprocessing_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return prepared_dfs, summary
