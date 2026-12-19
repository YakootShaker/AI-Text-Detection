"""Simple Streamlit web app for AI vs Human Text Detection."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from src.preprocessing import NLTKPreprocessor
from src.tokenization import UNK_ID, tokenize_recurrent

hf_logging.set_verbosity_error()

PROJECT_ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUTH_DISCLAIMER = (
    "Predictions are statistical estimates from models trained on HC3 "
    "(Human vs. early ChatGPT) and are NOT proof of authorship."
)

MODEL_OPTIONS: dict[str, str] = {
    "RoBERTa (raw)": "checkpoints/roberta/best_roberta_raw.pt",
    "BERT (raw)": "checkpoints/bert/best_bert_raw.pt",
    "LSTM (raw)": "checkpoints/lstm/best_lstm_raw.pt",
    "RNN (raw)": "checkpoints/rnn/best_rnn_raw.pt",
    "RoBERTa (preprocessed)": "checkpoints/roberta/best_roberta_preprocessed.pt",
    "BERT (preprocessed)": "checkpoints/bert/best_bert_preprocessed.pt",
    "LSTM (preprocessed)": "checkpoints/lstm/best_lstm_preprocessed.pt",
    "RNN (preprocessed)": "checkpoints/rnn/best_rnn_preprocessed.pt",
}

RAW_MODELS = [name for name in MODEL_OPTIONS if "(raw)" in name]

FALLBACK_HUMAN_SAMPLE = (
    "Honestly I used to mix up photosynthesis and cellular respiration all the time in "
    "high school! Basically plants grab sunlight, CO2, and water, make sugar for "
    "themselves, and dump oxygen as a byproduct—which is pretty convenient for the rest of us."
)
FALLBACK_AI_SAMPLE = (
    "Drinking enough water every day is important because it keeps our bodies hydrated "
    "and healthy. It helps regulate body temperature, supports digestion, and improves "
    "concentration. It also gives us the energy we need to stay active throughout the day."
)


# ---------------------------------------------------------------------------
# Model Definitions (matching training & notebooks 03-09)
# ---------------------------------------------------------------------------
class RNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        rnn_out, _ = self.rnn(self.embed_dropout(self.embedding(input_ids)))
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (rnn_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.head_dropout(pooled)).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(self.embed_dropout(self.embedding(input_ids)))
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (lstm_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.head_dropout(pooled)).squeeze(-1)


def build_classifier_head(head_type: str = "deep_required", dropout: float = 0.2) -> nn.Module:
    if head_type == "deep_required":
        return nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
    if head_type == "compact_alt":
        return nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
    raise ValueError(f"Unknown head_type: {head_type}")


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        head_type: str = "deep_required",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier_head = build_classifier_head(head_type=head_type, dropout=dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        cls_repr = self.encoder(**kwargs).last_hidden_state[:, 0, :]
        return self.classifier_head(cls_repr).squeeze(-1)


# ---------------------------------------------------------------------------
# Cached Loaders & Inference
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_preprocessor() -> NLTKPreprocessor:
    return NLTKPreprocessor()


@st.cache_resource(show_spinner=False)
def load_detector(checkpoint_rel: str) -> dict:
    ckpt_path = PROJECT_ROOT / checkpoint_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    arch = cfg["architecture"]

    if arch in ("RNN", "LSTM"):
        vocab_path = PROJECT_ROOT / cfg["vocab_path"]
        with vocab_path.open("r", encoding="utf-8") as f:
            token_to_id = json.load(f)["token_to_id"]
        cls = RNNClassifier if arch == "RNN" else LSTMClassifier
        model = cls(
            vocab_size=cfg["vocab_size"],
            embed_dim=cfg["embed_dim"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            bidirectional=cfg["bidirectional"],
        ).to(DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return {
            "model": model,
            "tokenizer": token_to_id,
            "config": cfg,
            "checkpoint": checkpoint_rel,
        }

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = TransformerClassifier(
        model_name=cfg["model_name"],
        head_type=cfg["head_type"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": cfg,
        "checkpoint": checkpoint_rel,
    }


@st.cache_data(show_spinner=False)
def load_benchmark_scores() -> tuple[dict[str, float], dict[str, float]]:
    hc3_scores: dict[str, float] = {}
    custom_scores: dict[str, float] = {}

    hc3_path = PROJECT_ROOT / "experiments/test_evaluation_results.json"
    if hc3_path.is_file():
        with hc3_path.open("r", encoding="utf-8") as f:
            for row in json.load(f).get("results", []):
                hc3_scores[f"{row['architecture']} ({row['variant']})"] = row["accuracy"]

    custom_path = PROJECT_ROOT / "experiments/custom_real_world_results.json"
    if custom_path.is_file():
        with custom_path.open("r", encoding="utf-8") as f:
            for row in json.load(f).get("models", []):
                custom_scores[row["model"]] = row["custom_accuracy"]

    return hc3_scores, custom_scores


@st.cache_data(show_spinner=False)
def load_sample_texts() -> tuple[str, str]:
    custom_json = PROJECT_ROOT / "data/custom/custom_qa_dataset.json"
    if custom_json.is_file():
        try:
            with custom_json.open("r", encoding="utf-8") as f:
                items = json.load(f).get("items", [])
            if len(items) >= 4:
                return items[3]["human_answer"], items[3]["ai_answer"]
            if items:
                return items[0]["human_answer"], items[0]["ai_answer"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return FALLBACK_HUMAN_SAMPLE, FALLBACK_AI_SAMPLE


@torch.no_grad()
def predict_text(detector: dict, text: str, threshold: float) -> dict:
    cfg = detector["config"]
    arch = cfg["architecture"]
    variant = cfg["variant"]
    max_length = cfg["max_length"]

    start = time.perf_counter()
    processed_text = (
        get_preprocessor().preprocess_text(text)
        if variant == "preprocessed"
        else str(text)
    )

    if arch in ("RNN", "LSTM"):
        token_to_id = detector["tokenizer"]
        tokens = tokenize_recurrent(processed_text, variant)[:max_length]
        ids = [token_to_id.get(tok, UNK_ID) for tok in tokens] if tokens else [UNK_ID]

        input_ids = torch.zeros((1, max_length), dtype=torch.long, device=DEVICE)
        attention_mask = torch.zeros((1, max_length), dtype=torch.long, device=DEVICE)
        input_ids[0, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
        attention_mask[0, : len(ids)] = 1
        logit = detector["model"](input_ids, attention_mask).item()
    else:
        enc = detector["tokenizer"](
            processed_text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(DEVICE)
        logit = detector["model"](input_ids, attention_mask, token_type_ids).item()

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    ai_prob = float(torch.sigmoid(torch.tensor(logit)).item())
    is_ai = ai_prob >= threshold

    return {
        "label": "AI" if is_ai else "Human",
        "is_ai": is_ai,
        "ai_prob": ai_prob,
        "human_prob": 1.0 - ai_prob,
        "processed_text": processed_text,
        "variant": variant,
        "elapsed_ms": elapsed_ms,
        "checkpoint": detector["checkpoint"],
    }


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI vs Human Text Detector",
    page_icon="🔍",
    layout="centered",
)

hc3_scores, custom_scores = load_benchmark_scores()
human_sample, ai_sample = load_sample_texts()

available_models = {
    name: rel_path
    for name, rel_path in MODEL_OPTIONS.items()
    if (PROJECT_ROOT / rel_path).is_file()
}

st.title("AI vs Human Text Detector")
st.write(
    "Paste any English text below to estimate whether it was written by a **Human** "
    "or generated by **AI** using the trained HC3 checkpoints."
)

if not available_models:
    st.error(
        "No trained model checkpoints were found in `checkpoints/`. "
        "Please make sure the `best_*.pt` files exist."
    )
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Mode",
        options=["Single model", "Compare 4 raw models", "Compare all models"],
        index=0,
    )

    selected_model_name = None
    if mode == "Single model":
        model_names = list(available_models.keys())
        default_idx = model_names.index("RoBERTa (raw)") if "RoBERTa (raw)" in model_names else 0
        selected_model_name = st.selectbox("Model", options=model_names, index=default_idx)

    threshold = st.slider(
        "AI decision threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Texts with P(AI) >= threshold are classified as AI.",
    )

    st.divider()
    st.caption(f"Device: `{DEVICE}`")
    if selected_model_name:
        if selected_model_name in hc3_scores:
            st.caption(f"HC3 Test Acc: **{hc3_scores[selected_model_name]:.2%}**")
        if selected_model_name in custom_scores:
            st.caption(f"Custom Q&A Acc: **{custom_scores[selected_model_name]:.0%}**")

# Quick sample buttons
if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""


def _set_sample(value: str) -> None:
    st.session_state["input_text"] = value


col_s1, col_s2, col_s3 = st.columns([1, 1, 0.7])
with col_s1:
    st.button("Try Human Sample", use_container_width=True, on_click=_set_sample, args=(human_sample,))
with col_s2:
    st.button("Try AI Sample", use_container_width=True, on_click=_set_sample, args=(ai_sample,))
with col_s3:
    st.button("Clear", use_container_width=True, on_click=_set_sample, args=("",))

user_text = st.text_area(
    "Text to analyze",
    key="input_text",
    height=180,
    placeholder="Paste or type a paragraph here...",
)

word_count = len(user_text.split()) if user_text.strip() else 0
st.caption(f"Word count: {word_count}")

analyze = st.button("Analyze Text", type="primary", use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("Please enter some text before analyzing.")
    elif mode == "Single model" and selected_model_name is not None:
        with st.spinner(f"Running {selected_model_name}..."):
            detector = load_detector(available_models[selected_model_name])
            result = predict_text(detector, user_text, threshold)

        st.divider()
        if result["is_ai"]:
            st.error(f"**Prediction: AI-generated** ({result['ai_prob']:.1%} AI probability)")
        else:
            st.success(f"**Prediction: Human-written** ({result['human_prob']:.1%} Human probability)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", result["label"])
        m2.metric("AI Probability", f"{result['ai_prob'] * 100:.1f}%")
        m3.metric("Human Probability", f"{result['human_prob'] * 100:.1f}%")

        st.caption("AI probability meter")
        st.progress(min(max(result["ai_prob"], 0.0), 1.0))

        with st.expander("Details"):
            st.write(f"- **Model:** `{selected_model_name}`")
            st.write(f"- **Checkpoint:** `{result['checkpoint']}`")
            st.write(f"- **Threshold:** `{threshold:.2f}`")
            st.write(f"- **Inference time:** `{result['elapsed_ms']:.1f} ms`")
            if result["variant"] == "preprocessed":
                st.write("**NLTK preprocessed input:**")
                st.code(result["processed_text"] or "(empty after preprocessing)", language="text")
    else:
        targets = (
            [m for m in RAW_MODELS if m in available_models]
            if mode == "Compare 4 raw models"
            else list(available_models.keys())
        )
        rows = []
        with st.spinner(f"Running {len(targets)} models..."):
            for name in targets:
                detector = load_detector(available_models[name])
                res = predict_text(detector, user_text, threshold)
                rows.append(
                    {
                        "Model": name,
                        "Prediction": res["label"],
                        "AI Prob (%)": round(res["ai_prob"] * 100.0, 1),
                        "Human Prob (%)": round(res["human_prob"] * 100.0, 1),
                        "HC3 Test Acc": f"{hc3_scores[name]:.2%}" if name in hc3_scores else "—",
                        "Latency (ms)": round(res["elapsed_ms"], 1),
                    }
                )

        ai_votes = sum(1 for r in rows if r["Prediction"] == "AI")
        st.divider()
        st.info(f"**Consensus:** {ai_votes} / {len(rows)} models predict **AI** (threshold = {threshold:.2f}).")

        df_results = pd.DataFrame(rows)
        st.dataframe(
            df_results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "AI Prob (%)": st.column_config.ProgressColumn(
                    "AI Probability",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Human Prob (%)": st.column_config.NumberColumn(
                    "Human Prob",
                    format="%.1f%%",
                ),
            },
        )

st.divider()
st.caption(f"Note: {AUTH_DISCLAIMER}")
