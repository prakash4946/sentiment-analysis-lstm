"""Metrics plus a bag-of-words baseline that cannot handle negation."""
from __future__ import annotations

import numpy as np

from .data import Vocabulary


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


class BagOfWordsBaseline:
    """Logistic regression on token counts (order-blind by construction)."""

    def __init__(self, vocab: Vocabulary) -> None:
        self.vocab = vocab
        self.w = np.zeros(len(vocab))
        self.b = 0.0

    def _counts(self, sentences: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(sentences), len(self.vocab)))
        for i, sent in enumerate(sentences):
            for tok in sent:
                X[i, self.vocab.token_to_id.get(tok, 1)] += 1
        return X

    def fit(self, sentences: list[list[str]], y: np.ndarray, epochs: int = 300,
            lr: float = 0.5) -> "BagOfWordsBaseline":
        X = self._counts(sentences)
        for _ in range(epochs):
            probs = 1.0 / (1.0 + np.exp(-(X @ self.w + self.b)))
            grad = (probs - y) / len(y)
            self.w -= lr * (X.T @ grad + 1e-4 * self.w)
            self.b -= lr * grad.sum()
        return self

    def predict(self, sentences: list[list[str]]) -> np.ndarray:
        logits = self._counts(sentences) @ self.w + self.b
        return (logits > 0).astype(int)
