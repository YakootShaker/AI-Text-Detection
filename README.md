# AI vs Human Text Detection

A reproducible deep learning system for binary classification of **Human (`0`)** vs. **AI-generated (`1`)** text using the English **HC3** dataset (`Hello-SimpleAI/HC3`). The project compares **RNN** and **LSTM** classifiers trained from scratch against pretrained **BERT** (`bert-base-uncased`) and **RoBERTa** (`roberta-base`) encoders across original (raw) and NLTK-preprocessed text.

## Project Structure

```text
data/
  raw/            # Downloaded English HC3 dataset (hc3_all.jsonl)
  splits/         # Fixed 70/10/20 splits, split_ids.csv, and split_metadata.json
  processed/      # Dual-version splits (original + NLTK preprocessed text)
Docs/             # Project specification
figures/          # Generated EDA, split, preprocessing, and tokenization plots
notebooks/        # Step-by-step executable notebooks
src/              # Reusable Python modules
vocabularies/     # Training-only recurrent vocabularies & transformer tokenizer summary
requirements.txt  # Python dependencies
```

## Setup & Reproducible Execution

```bash
pip install -r requirements.txt
```

Run notebooks in order from the repository root (all paths are resolved relative to the project root, with fixed seed `SEED = 42`):
1. `notebooks/01_data_exploration_and_splitting.ipynb`
2. `notebooks/02_preprocessing_and_tokenization.ipynb`

---

## Completed Work

### Step 1 — Dataset Loading, Exploration & Leak-Free Stratified Splitting
- **Module:** `src/data_preparation.py` | **Notebook:** `notebooks/01_data_exploration_and_splitting.ipynb`
- **Dataset (`Hello-SimpleAI/HC3`, `all.jsonl`):**
  - `24,322` raw questions → **`23,865` eligible question pairs** (`457` skipped, all missing a ChatGPT answer) → **`47,730` text samples** (`23,865` Human `0` / `23,865` AI `1`).
  - **Text Lengths:** Human answers average `134.8` words (median `87`, p95 `409`); ChatGPT answers average `180.2` words (median `180`, p95 `280`).
- **Duplicate-Safe Grouping (Zero Leakage):**
  - Connected components (Union-Find) group all questions sharing exact or whitespace/case-normalized duplicate questions (`1,062` rows) or duplicate answers (`4,246` rows) into **`22,205` independent groups** (`1,569` multi-question clusters, max size `21`).
- **Source-Stratified 70/10/20 Split (`SEED = 42`):**
  - Split at the question level via `StratifiedGroupKFold(n_splits=10)` stratified by `source` (`reddit_eli5`, `finance`, `medicine`, `open_qa`, `wiki_csai`):
    - **Train:** `16,714` questions / `33,428` samples (`70.04%` — exact 50/50 Human/AI)
    - **Validation:** `2,391` questions / `4,782` samples (`10.02%` — exact 50/50 Human/AI)
    - **Test:** `4,760` questions / `9,520` samples (`19.95%` — exact 50/50 Human/AI)
  - **Leakage Verification:** `0` cross-split overlaps for `question_id`, `group_id`, exact/normalized questions, and exact/normalized answers.
- **Artifacts:** `data/splits/split_ids.csv`, `data/splits/split_metadata.json`, `data/splits/{train,validation,test}.csv`, and figures `figures/01_class_and_source_distribution.png`, `02_text_length_distribution.png`, `03_split_stratification.png`.

### Step 2 — Dual-Version NLTK Preprocessing, Training-Only Vocabularies & Tokenization
- **Modules:** `src/preprocessing.py`, `src/tokenization.py` | **Notebook:** `notebooks/02_preprocessing_and_tokenization.ipynb`
- **Dual Text Versions (`data/processed/{train,validation,test}.csv`):**
  - Every fixed split retains unmodified original `text` alongside `preprocessed_text`, produced identically across splits via stateless `NLTKPreprocessor`:
    1. Lowercase characters
    2. Normalize literal `\n`/`\r`/`\t` escapes and negative contractions (including HC3 Reddit's Penn-Treebank spaced forms `do n't`, `ca n't`, `wo n't`) before punctuation stripping to avoid spurious `'n'` / `'ca'` / `'wo'` / `'n<word>'` shortcuts
    3. Remove punctuation (`[^\w\s]|_`)
    4. Tokenize with NLTK (`word_tokenize`), remove NLTK English stop words, and apply POS-aware WordNet lemmatization (`PerceptronTagger` + `WordNetLemmatizer`)
  - Mean word length drops `48.3%` on `train` (`157.3 → 80.8` words) with `0` empty documents across all `47,730` rows.
- **Training-Only Recurrent Vocabularies (`min_freq = 2`, `max_size = 30,000`, `<PAD> = 0`, `<UNK> = 1`):**
  - `vocabularies/vocab_raw.json`: `30,000` tokens (`99.02%` train coverage, `1.57%` validation OOV; Unicode-aware raw tokenization preserving casing, contractions, and punctuation).
  - `vocabularies/vocab_preprocessed.json`: `28,447` tokens (`99.39%` train coverage, `1.59%` validation OOV).
- **Pretrained Transformer Tokenizers & PyTorch DataLoaders:**
  - Configured `bert-base-uncased` (`30,522` tokens) and `roberta-base` (`50,265` tokens) with padding, truncation, and attention masks via `TransformerCollator`, `make_transformer_dataloader`, and `make_recurrent_dataloader`.
  - Saved full diagnostics to `vocabularies/tokenizers_summary.json` and plots `figures/04_raw_vs_preprocessed_lengths.png`, `05_token_length_and_vocab_coverage.png`.
- **Test-Set Isolation:**
  - `load_prepared_splits(..., include_test=False)` exposes only `train` and `validation` by default.
  - Blind audit confirmed `0` test-only tokens and `0` validation-only tokens in both vocabularies, with 100% row alignment to Step 1's `split_ids.csv`.

---

## Upcoming Steps
- **Step 3:** Implement the four mandatory architectures (**RNN**, **LSTM**, **BERT**, **RoBERTa** with `768 → 512 → 256 → 128 → 64 → 1` head), BCE loss, Adam, sigmoid inference, frozen vs. fine-tuned transformer training, and per-epoch validation checkpointing.
- **Step 4:** Controlled hyperparameter, preprocessing, fine-tuning, and classifier-head experiments using validation data only.
- **Step 5:** Final evaluation on the untouched test set, error analysis across topics and text lengths, Python inference function, and technical report.
