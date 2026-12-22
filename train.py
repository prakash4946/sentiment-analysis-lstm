"""Train the LSTM sentiment classifier; write results.json."""
from __future__ import annotations

import json
from pathlib import Path

from src.data import Vocabulary, generate_sentences, train_test_split
from src.evaluate import BagOfWordsBaseline, classification_metrics
from src.model import LSTMClassifier

EXAMPLES = [
    "the movie was brilliant",
    "the movie was not brilliant",
    "the meal was not terrible",
    "honestly the hotel felt awful",
    "the concert was really wonderful",
]


def main() -> dict:
    sentences, labels = generate_sentences(n_per_class=900, seed=42)
    train_s, y_train, test_s, y_test = train_test_split(sentences, labels)
    # Vocabulary from the training split only (no test-set leakage).
    vocab = Vocabulary(train_s)
    X_train, len_train = vocab.encode_batch(train_s)
    X_test, len_test = vocab.encode_batch(test_s)

    model = LSTMClassifier(len(vocab)).fit(X_train, len_train, y_train, epochs=80)
    lstm_metrics = classification_metrics(y_test, model.predict(X_test, len_test))

    baseline = BagOfWordsBaseline(vocab).fit(train_s, y_train)
    bow_metrics = classification_metrics(y_test, baseline.predict(test_s))

    # Accuracy specifically on negated test sentences (the hard slice).
    neg_mask = [("not" in s) for s in test_s]
    import numpy as np

    neg_mask_arr = np.array(neg_mask)
    lstm_pred = model.predict(X_test, len_test)
    bow_pred = baseline.predict(test_s)

    examples = []
    for text in EXAMPLES:
        tokens = text.split()
        X, lengths = vocab.encode_batch([tokens])
        pred = int(model.predict(X, lengths)[0])
        examples.append(
            {"text": text, "predicted": "positive" if pred else "negative"}
        )

    results = {
        "data": "synthetic templated sentiment sentences with negation (seed=42)",
        "vocab_size": len(vocab),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "model": (
            "LSTM from scratch (emb 16, hidden 24), embeddings+gates+readout "
            "trained end-to-end by BPTT with Adam, 80 epochs"
        ),
        "lstm_test_accuracy": round(lstm_metrics["accuracy"], 4),
        "lstm_test_f1": round(lstm_metrics["f1"], 4),
        "lstm_precision": round(lstm_metrics["precision"], 4),
        "lstm_recall": round(lstm_metrics["recall"], 4),
        "lstm_confusion": lstm_metrics["confusion"],
        "bag_of_words_test_accuracy": round(bow_metrics["accuracy"], 4),
        "bag_of_words_test_f1": round(bow_metrics["f1"], 4),
        "negated_test_sentences": int(neg_mask_arr.sum()),
        "lstm_accuracy_on_negated": round(
            float((lstm_pred[neg_mask_arr] == y_test[neg_mask_arr]).mean()), 4
        ),
        "bag_of_words_accuracy_on_negated": round(
            float((bow_pred[neg_mask_arr] == y_test[neg_mask_arr]).mean()), 4
        ),
        "final_training_loss": round(model.loss_history[-1], 4),
        "example_predictions": examples,
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
