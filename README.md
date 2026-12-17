# AI vs Human Text Detection

A reproducible deep learning project for binary classification of **Human (`0`)** vs. **AI-generated (`1`)** text on the English **HC3** dataset (`Hello-SimpleAI/HC3`). The project systematically compares **Vanilla RNN** and **LSTM** models trained from scratch against pretrained **BERT** (`bert-base-uncased`) and **RoBERTa** (`roberta-base`) encoders across original (raw) and NLTK-preprocessed text.

## Project Structure

```text
data/
  raw/            # Downloaded English HC3 dataset (hc3_all.jsonl)
  splits/         # Fixed 70/10/20 splits, split_ids.csv, and split_metadata.json
  processed/      # Dual-version splits (original + NLTK preprocessed text)
Docs/             # Project specification
experiments/      # JSON experiment logs (48 runs) & untouched test evaluation metrics
figures/          # 17 publication-ready EDA, training, ablation & error-analysis plots
notebooks/        # 8 executable, self-contained notebooks (01 through 08)
src/              # Reusable preparation helpers (Steps 1–2)
vocabularies/     # Training-only recurrent vocabularies & transformer tokenizer summary
checkpoints/      # Per-epoch & best-on-validation checkpoints (gitignored due to size)
requirements.txt  # Python dependencies
```

## Setup & Reproducible Execution

```bash
pip install -r requirements.txt
```

Run the notebooks sequentially from the project root (`SEED = 42` fixed throughout; Notebooks `03`–`08` are 100% self-contained with all model, training, evaluation, and inference code inline):

1. [`notebooks/01_data_exploration_and_splitting.ipynb`](notebooks/01_data_exploration_and_splitting.ipynb) — Download English HC3, pair Human/ChatGPT answers, inspect class/length stats, Union-Find duplicate grouping, stratified 70/10/20 split, save `split_ids.csv`.
2. [`notebooks/02_preprocessing_and_tokenization.ipynb`](notebooks/02_preprocessing_and_tokenization.ipynb) — Dual-version NLTK preprocessing (lowercase, escape/contraction normalization, punctuation & stopword removal, POS-aware lemmatization), training-only recurrent vocabularies, pretrained BERT/RoBERTa tokenizers, test-isolation audit.
3. [`notebooks/03_rnn_model.ipynb`](notebooks/03_rnn_model.ipynb) — From-scratch Bidirectional Vanilla RNN (10 validation-only runs across raw/preprocessed, 3 LRs, hidden size, dropout).
4. [`notebooks/04_lstm_model.ipynb`](notebooks/04_lstm_model.ipynb) — From-scratch Bidirectional LSTM (10 validation-only runs matching RNN).
5. [`notebooks/05_bert_model.ipynb`](notebooks/05_bert_model.ipynb) — Pretrained `bert-base-uncased` with required `768→512→256→128→64→1` head vs. compact `768→256→1` head, frozen encoder vs. 2-layer fine-tuning (`encoder.layer.10–11`), 14 runs.
6. [`notebooks/06_roberta_model.ipynb`](notebooks/06_roberta_model.ipynb) — Pretrained `roberta-base` with identical controlled ablations, 14 runs.
7. [`notebooks/07_evaluation_and_error_analysis.ipynb`](notebooks/07_evaluation_and_error_analysis.ipynb) — **Only** notebook touching `test.csv` (`9,520` samples): full metrics, confusion matrices, cross-model comparisons, topic & length error analysis, and limitations discussion.
8. [`notebooks/08_inference.ipynb`](notebooks/08_inference.ipynb) — Reusable Python inference function (`load_detector` & `predict_ai_text`) loading any saved checkpoint + matching vocabulary/tokenizer, returning predicted class, sigmoid AI probability, and authorship disclaimer.

---

## Dataset & Preparation Summary (`SEED = 42`)

- **Eligible Pairs (`Hello-SimpleAI/HC3`, `all.jsonl`):** `24,322` raw questions → **`23,865` eligible question pairs** (`457` skipped due to missing ChatGPT answer) → **`47,730` samples** (`23,865` Human `0`, `23,865` AI `1`).
- **Zero-Leakage Stratified 70/10/20 Split:** Union-Find groups all duplicate questions and answers into `22,205` connected groups before `StratifiedGroupKFold(n_splits=10)` stratified by `source` (`reddit_eli5`, `finance`, `medicine`, `open_qa`, `wiki_csai`):
  - **Train:** `33,428` samples (`70.04%`) | **Validation:** `4,782` (`10.02%`) | **Test:** `9,520` (`19.95%`).
  - Cross-split overlaps (questions, answers, groups): **`0`**.
- **Dual Text Versions & Training-Only Vocabularies:**
  - NLTK preprocessing reduces mean word length by `48.3%` (`157.3 → 80.8` words) with `0` empty documents.
  - `vocabularies/vocab_raw.json`: `30,000` tokens (`99.02%` train coverage, `1.57%` val OOV); `vocabularies/vocab_preprocessed.json`: `28,447` tokens (`99.39%` train coverage, `1.59%` val OOV); `0` validation-only or test-only tokens leaked.

---

## Final Untouched Test-Set Results (`n = 9,520`, Positive Class = AI `1`, Threshold = `0.5`)

| Architecture | Variant | Best Config / Mode | Val Acc | Test Acc | Precision | Recall | Specificity | F1-Score | TN / FP / FN / TP | Test Time (GPU) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **RoBERTa** | **raw** | `finetune_last_2` (`lr=2e-5`) | `0.9973` | **`0.9981`** | `0.9964` | `0.9998` | `0.9964` | **`0.9981`** | `4,743 / 17 / 1 / 4,759` | `46.9s` (`4.93 ms`) |
| **BERT** | **raw** | `frozen` (`lr=1e-3`) | `0.9877` | **`0.9870`** | `0.9864` | `0.9876` | `0.9863` | **`0.9870`** | `4,695 / 65 / 59 / 4,701` | `47.2s` (`4.96 ms`) |
| **LSTM** | **raw** | `h=256, d=0.3, lr=2e-3` | `0.9854` | **`0.9866`** | `0.9855` | `0.9876` | `0.9855` | **`0.9866`** | `4,691 / 69 / 59 / 4,701` | `3.0s` (`0.32 ms`) |
| **RNN** | **raw** | `h=128, d=0.3, lr=1e-3` | `0.9519` | **`0.9575`** | `0.9356` | `0.9826` | `0.9324` | **`0.9585`** | `4,438 / 322 / 83 / 4,677` | `2.4s` (`0.25 ms`) |
| **RoBERTa** | **preprocessed** | `finetune_last_2` (`lr=5e-5`) | `0.9732` | **`0.9779`** | `0.9712` | `0.9851` | `0.9708` | **`0.9781`** | `4,621 / 139 / 71 / 4,689` | `43.8s` (`4.60 ms`) |
| **BERT** | **preprocessed** | `finetune_last_2` (`lr=2e-5`) | `0.9684` | **`0.9707`** | `0.9624` | `0.9796` | `0.9618` | **`0.9710`** | `4,578 / 182 / 97 / 4,663` | `44.7s` (`4.70 ms`) |
| **LSTM** | **preprocessed** | `h=128, d=0.5, lr=2e-3` | `0.9490` | **`0.9509`** | `0.9454` | `0.9571` | `0.9448` | **`0.9513`** | `4,497 / 263 / 204 / 4,556` | `1.2s` (`0.13 ms`) |
| **RNN** | **preprocessed** | `h=128, d=0.3, lr=1e-3` | `0.9345` | **`0.9436`** | `0.9494` | `0.9372` | `0.9500` | **`0.9432`** | `4,522 / 238 / 299 / 4,461` | `0.8s` (`0.08 ms`) |

### Key Findings
- **Architecture Hierarchy:** `RoBERTa > BERT > LSTM > RNN` holds consistently on both raw and preprocessed text. LSTM (`98.66%`) nearly matches frozen BERT (`98.70%`) while running **15.6× faster** at inference.
- **Preprocessing Tradeoff:** Raw text beats NLTK-preprocessed text across all 4 models (mean `+2.16%` test accuracy), showing punctuation, stopwords, and casing carry vital authorship cues.
- **Fine-Tuning & Classifier Head:** Unfreezing the top 2 transformer layers boosts preprocessed text accuracy by `+1.36%` (BERT) and `+1.29%` (RoBERTa), and pushes RoBERTa raw to `99.81%`. The required deep head (`768→512→256→128→64→1`) consistently outperformed the compact `768→256→1` head.
- **Error Patterns & Limitations:** Errors concentrate in formal Wikipedia articles (`wiki_csai`, false positives) and short Q&A answers (`open_qa`). Because HC3 captures 2022–2023 ChatGPT (GPT-3.5), accuracy will degrade on newer LLMs, style-steered prompts, or paraphrased text—**predictions are statistical estimates, never proof of authorship**.
