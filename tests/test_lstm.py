import unittest

import numpy as np

from src.data import Vocabulary, generate_sentences, train_test_split
from src.evaluate import BagOfWordsBaseline, classification_metrics
from src.model import LSTMClassifier


class TestData(unittest.TestCase):
    def test_balanced_and_vocab(self):
        sentences, labels = generate_sentences(n_per_class=50, seed=1)
        self.assertEqual(int(labels.sum()), 50)
        vocab = Vocabulary(sentences)
        X, lengths = vocab.encode_batch(sentences)
        self.assertEqual(X.shape[0], 100)
        self.assertTrue((lengths > 0).all())


class TestGradients(unittest.TestCase):
    def test_bptt_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        model = LSTMClassifier(vocab_size=12, embedding_dim=4, hidden_dim=5, seed=1)
        X = rng.integers(2, 12, size=(6, 5))
        lengths = np.array([5, 4, 3, 5, 2, 4])
        y = np.array([0, 1, 1, 0, 1, 0])
        _, grads = model.loss_and_grads(X, lengths, y)
        eps = 1e-5
        checks = [("E", (3, 1)), ("Wx", (2, 7)), ("Wh", (1, 12)),
                  ("b", (6,)), ("Wo", (2, 1)), ("bo", (0,))]
        for name, idx in checks:
            original = model.params[name][idx]
            model.params[name][idx] = original + eps
            loss_plus, _ = model.loss_and_grads(X, lengths, y)
            model.params[name][idx] = original - eps
            loss_minus, _ = model.loss_and_grads(X, lengths, y)
            model.params[name][idx] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            self.assertAlmostEqual(
                grads[name][idx], numeric, delta=1e-5,
                msg=f"gradient mismatch for {name}{idx}",
            )


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sentences, labels = generate_sentences(n_per_class=400, seed=9)
        cls.train_s, cls.y_train, cls.test_s, cls.y_test = train_test_split(
            sentences, labels
        )
        cls.vocab = Vocabulary(cls.train_s)
        X_train, len_train = cls.vocab.encode_batch(cls.train_s)
        cls.X_test, cls.len_test = cls.vocab.encode_batch(cls.test_s)
        cls.model = LSTMClassifier(len(cls.vocab)).fit(
            X_train, len_train, cls.y_train, epochs=60
        )

    def test_loss_decreases(self):
        self.assertLess(self.model.loss_history[-1], self.model.loss_history[0])

    def test_accuracy_well_above_chance(self):
        acc = self.model.accuracy(self.X_test, self.len_test, self.y_test)
        self.assertGreater(acc, 0.85)

    def test_negation_handled(self):
        for text, expected in [
            ("the movie was not good", 0),
            ("the movie was not bad", 1),
        ]:
            X, lengths = self.vocab.encode_batch([text.split()])
            self.assertEqual(int(self.model.predict(X, lengths)[0]), expected)

    def test_metrics_and_baseline_run(self):
        baseline = BagOfWordsBaseline(self.vocab).fit(self.train_s, self.y_train)
        metrics = classification_metrics(self.y_test, baseline.predict(self.test_s))
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)
        self.assertEqual(
            sum(metrics["confusion"].values()), len(self.y_test)
        )



class TestSecurityBounds(unittest.TestCase):
    def test_encode_batch_truncates_long_sequences(self):
        vocab = Vocabulary([["good", "movie"]])
        X, lengths = vocab.encode_batch([["good"] * 10_000, ["good", "movie"]])
        self.assertLessEqual(X.shape[1], 128)
        self.assertEqual(int(lengths[0]), 128)
        self.assertEqual(int(lengths[1]), 2)

    def test_vocabulary_built_from_train_only(self):
        from pathlib import Path
        self.assertIn("Vocabulary(train_s)", Path("train.py").read_text())
        vocab = Vocabulary([["good", "movie"]])
        self.assertNotIn("testonlytoken", vocab.token_to_id)
        self.assertEqual(vocab.encode(["testonlytoken"]), [1])  # <unk>

if __name__ == "__main__":
    unittest.main()
