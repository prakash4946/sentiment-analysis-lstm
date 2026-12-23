"""Synthetic sentiment sentences with negation.

Templates combine a noun, an optional intensifier, an optional
negation ('not'), and a polar adjective.  Negation flips the label,
so a bag-of-words model -- which sees 'not' + 'good' as an unordered
set -- is systematically misled, while a sequence model can learn
that 'not' modifies what follows.  Vocabulary is tiny (~50 words)
and sentences are templated; this is a teaching dataset, not a
benchmark (see README for the scale-up path to real corpora).
"""
from __future__ import annotations

import numpy as np

MAX_SEQUENCE_LENGTH = 128

POSITIVE_WORDS = [
    "good", "great", "excellent", "lovely", "brilliant",
    "enjoyable", "fantastic", "wonderful", "superb", "delightful",
]
NEGATIVE_WORDS = [
    "bad", "terrible", "awful", "boring", "dreadful",
    "poor", "horrible", "disappointing", "weak", "tedious",
]
NOUNS = ["movie", "book", "meal", "hotel", "concert", "play", "trip", "service"]
INTENSIFIERS = ["very", "really", "quite", "truly"]
OPENERS = [[], ["honestly"], ["overall"], ["frankly"]]


def _make_sentence(rng: np.random.Generator, label: int) -> list[str]:
    noun = str(rng.choice(NOUNS))
    negated = rng.random() < 0.35
    # Pick an adjective whose polarity, after optional negation,
    # matches the label: positive label = (pos word, no negation)
    # or (neg word, negated).
    want_positive_word = (label == 1) != negated
    word = str(rng.choice(POSITIVE_WORDS if want_positive_word else NEGATIVE_WORDS))
    tokens: list[str] = list(OPENERS[int(rng.integers(0, len(OPENERS)))])
    style = rng.integers(0, 3)
    if style == 0:
        tokens += ["the", noun, "was"]
    elif style == 1:
        tokens += ["i", "thought", "the", noun, "was"]
    else:
        tokens += ["the", noun, "felt"]
    if negated:
        tokens.append("not")
    if rng.random() < 0.4:
        tokens.append(str(rng.choice(INTENSIFIERS)))
    tokens.append(word)
    if rng.random() < 0.25:  # neutral trailing clause (distractor)
        tokens += ["and", "the", str(rng.choice(NOUNS)), "was", "okay"]
    return tokens


def generate_sentences(
    n_per_class: int = 900, seed: int = 42
) -> tuple[list[list[str]], np.ndarray]:
    rng = np.random.default_rng(seed)
    sentences, labels = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            sentences.append(_make_sentence(rng, label))
            labels.append(label)
    order = rng.permutation(len(labels))
    return [sentences[i] for i in order], np.array(labels)[order]


class Vocabulary:
    """Token <-> id mapping with PAD=0 and UNK=1."""

    def __init__(self, sentences: list[list[str]]) -> None:
        tokens = sorted({tok for sent in sentences for tok in sent})
        self.token_to_id = {"<pad>": 0, "<unk>": 1}
        self.token_to_id.update({tok: i + 2 for i, tok in enumerate(tokens)})
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, sentence: list[str]) -> list[int]:
        return [self.token_to_id.get(tok, 1) for tok in sentence]

    def encode_batch(
        self, sentences: list[list[str]],
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Truncate to ``max_length``, pad, and return true lengths.

        The cap bounds the padded matrix (and LSTM unroll) regardless of
        input size; longer sequences are truncated, not allocated.
        """
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        cap = min(max_length, MAX_SEQUENCE_LENGTH)
        encoded = [self.encode(s)[:cap] for s in sentences]
        lengths = np.array([len(e) for e in encoded], dtype=int)
        width = int(lengths.max()) if lengths.size else 0
        padded = np.zeros((len(encoded), width), dtype=int)
        for i, e in enumerate(encoded):
            padded[i, : len(e)] = e
        return padded, lengths


def train_test_split(
    sentences: list[list[str]],
    labels: np.ndarray,
    test_fraction: float = 0.25,
    seed: int = 3,
) -> tuple[list[list[str]], np.ndarray, list[list[str]], np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    n_test = int(len(labels) * test_fraction)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return (
        [sentences[i] for i in train_idx],
        labels[train_idx],
        [sentences[i] for i in test_idx],
        labels[test_idx],
    )
