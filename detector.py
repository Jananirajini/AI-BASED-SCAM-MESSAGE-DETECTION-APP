"""
AI-Based Scam Message Detector - Core ML & Heuristic Engine.
Trains a TF-IDF + Logistic Regression / Multinomial Naive Bayes classifier
and extracts interpretable red-flag indicators for scam/phishing messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


RED_FLAG_PATTERNS: List[Tuple[str, str]] = [
    ("Urgency / Threat", r"\b(urgent|immediately|suspended|blocked|final notice|within \d+ hours?|expire[sd]?|act now)\b"),
    ("Suspicious Link / Shortener", r"(https?://\S+|www\.\S+|bit\.ly|tinyurl|\.xyz|\.tk|\.ga|\.cn|\.info)"),
    ("Credential / Financial Ask", r"\b(pin|cvv|password|otp|kyc|aadhaar|pan|ssn|billing info|card number|bank account)\b"),
    ("Prize / Lottery / Crypto Bait", r"\b(won|winner|congratulations|gift card|prize|claim now|giveaway|btc|crypto|0% interest)\b"),
    ("Too-Good-To-Be-True Job", r"\b(work from home|earn \$\d+|no credit check|instant approval|liking .* videos)\b"),
]


@dataclass
class EvaluationResult:
    model_name: str
    accuracy: float
    f1_scam: float
    confusion_mat: np.ndarray
    report_text: str


class ScamDetector:
    """Wrapper around a scikit-learn text classification pipeline plus red-flag rules."""

    def __init__(self, model_type: str = "logistic_regression") -> None:
        self.model_type = model_type
        self.pipeline: Pipeline | None = None

    def _build_pipeline(self) -> Pipeline:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )
        if self.model_type == "naive_bayes":
            clf = MultinomialNB(alpha=0.5)
        else:
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

        return Pipeline([("tfidf", vectorizer), ("clf", clf)])

    def fit(self, df: pd.DataFrame, test_size: float = 0.2) -> EvaluationResult:
        """Train the classifier on a DataFrame containing `message` and `label` columns."""
        clean_df = df.dropna(subset=["message", "label"]).copy()
        clean_df["message"] = clean_df["message"].astype(str).str.strip()
        clean_df["target"] = (
            clean_df["label"].astype(str).str.strip().str.lower().isin({"scam", "spam", "phishing", "1", "true"})
        ).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            clean_df["message"],
            clean_df["target"],
            test_size=test_size,
            random_state=42,
            stratify=clean_df["target"] if clean_df["target"].nunique() > 1 else None,
        )

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        report = classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate", "Scam"],
            zero_division=0,
        )

        display_name = "Multinomial Naive Bayes" if self.model_type == "naive_bayes" else "Logistic Regression"
        return EvaluationResult(
            model_name=display_name,
            accuracy=acc,
            f1_scam=f1,
            confusion_mat=cm,
            report_text=report,
        )

    def predict_message(self, message: str) -> Dict[str, object]:
        """Return scam probability, verdict, and matched heuristic red flags."""
        if self.pipeline is None:
            raise RuntimeError("Model has not been trained yet.")

        text = (message or "").strip()
        if not text:
            return {
                "scam_probability": 0.0,
                "verdict": "Empty Input",
                "risk_level": "None",
                "flags": [],
            }

        probs = self.pipeline.predict_proba([text])[0]
        scam_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])

        flags = self.detect_red_flags(text)
        # Slight boost when multiple explicit phishing patterns appear
        adjusted_prob = min(1.0, scam_prob + 0.05 * max(0, len(flags) - 1))

        if adjusted_prob >= 0.70:
            verdict, risk = "Likely Scam", "High"
        elif adjusted_prob >= 0.40:
            verdict, risk = "Suspicious", "Medium"
        else:
            verdict, risk = "Likely Legitimate", "Low"

        return {
            "scam_probability": adjusted_prob,
            "verdict": verdict,
            "risk_level": risk,
            "flags": flags,
        }

    @staticmethod
    def detect_red_flags(message: str) -> List[Dict[str, str]]:
        """Identify interpretable phishing/scam cues in the message."""
        matches: List[Dict[str, str]] = []
        for category, pattern in RED_FLAG_PATTERNS:
            found = re.findall(pattern, message, flags=re.IGNORECASE)
            if found:
                sample = found[0] if isinstance(found[0], str) else found[0][0]
                matches.append({"category": category, "match": str(sample)})
        return matches


def load_sample_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset from CSV and validate required columns."""
    df = pd.read_csv(csv_path)
    required = {"message", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    return df
