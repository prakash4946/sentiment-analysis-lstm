"""LSTM sequence classifier from scratch in numpy, trained by BPTT.

Embeddings, all four LSTM gates, and the classification readout are
trained end-to-end with full backpropagation through time and Adam --
nothing is frozen.  Gate equations per step t (i, f, g, o order):

    i = sigmoid(x_t W_xi + h_{t-1} W_hi + b_i)     input gate
    f = sigmoid(x_t W_xf + h_{t-1} W_hf + b_f)     forget gate
    g = tanh   (x_t W_xg + h_{t-1} W_hg + b_g)     candidate
    o = sigmoid(x_t W_xo + h_{t-1} W_ho + b_o)     output gate
    c_t = f * c_{t-1} + i * g
    h_t = o * tanh(c_t)

The final hidden state (at each sequence's true length) feeds a
linear softmax readout.  Analytic gradients are verified against
finite differences in the test suite.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class LSTMClassifier:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 16,
        hidden_dim: int = 24,
        n_classes: int = 2,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.n_classes = n_classes
        scale = lambda *shape: rng.normal(0, 0.1, size=shape)  # noqa: E731
        self.params: dict[str, np.ndarray] = {
            "E": rng.normal(0, 0.3, size=(vocab_size, embedding_dim)),
            "Wx": scale(embedding_dim, 4 * hidden_dim),
            "Wh": scale(hidden_dim, 4 * hidden_dim),
            "b": np.zeros(4 * hidden_dim),
            "Wo": scale(hidden_dim, n_classes),
            "bo": np.zeros(n_classes),
        }
        # Forget-gate bias starts at 1 so the cell remembers by default.
        self.params["b"][hidden_dim : 2 * hidden_dim] = 1.0
        self.loss_history: list[float] = []

    # ---- forward ---------------------------------------------------
    def _forward(self, X: np.ndarray, lengths: np.ndarray):
        p, H = self.params, self.hidden_dim
        n, T = X.shape
        h = np.zeros((n, H))
        c = np.zeros((n, H))
        caches = []
        hs = []
        for t in range(T):
            x_emb = p["E"][X[:, t]]
            gates = x_emb @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = _sigmoid(gates[:, 0:H])
            f = _sigmoid(gates[:, H : 2 * H])
            g = np.tanh(gates[:, 2 * H : 3 * H])
            o = _sigmoid(gates[:, 3 * H : 4 * H])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            caches.append((X[:, t], x_emb, h_prev, c_prev, i, f, g, o, tanh_c))
            hs.append(h)
        # Final hidden state at each sequence's true length.
        h_final = np.stack([hs[lengths[k] - 1][k] for k in range(n)])
        logits = h_final @ p["Wo"] + p["bo"]
        return logits, h_final, caches

    def predict(self, X: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        logits, _, _ = self._forward(X, lengths)
        return logits.argmax(axis=1)

    def accuracy(self, X: np.ndarray, lengths: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X, lengths) == y).mean())

    # ---- loss + gradients (full BPTT) ------------------------------
    def loss_and_grads(
        self, X: np.ndarray, lengths: np.ndarray, y: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        p, H = self.params, self.hidden_dim
        n, T = X.shape
        logits, h_final, caches = self._forward(X, lengths)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Wo"] = h_final.T @ dlogits
        grads["bo"] = dlogits.sum(axis=0)
        dh_final = dlogits @ p["Wo"].T

        dh_next = np.zeros((n, H))
        dc_next = np.zeros((n, H))
        for t in reversed(range(T)):
            tokens, x_emb, h_prev, c_prev, i, f, g, o, tanh_c = caches[t]
            dh = dh_next.copy()
            at_end = lengths - 1 == t          # gradient enters here
            dh[at_end] += dh_final[at_end]
            do = dh * tanh_c
            dc = dc_next + dh * o * (1.0 - tanh_c**2)
            df, di, dg = dc * c_prev, dc * g, dc * i
            dc_next = dc * f
            dgates = np.concatenate(
                [
                    di * i * (1 - i),
                    df * f * (1 - f),
                    dg * (1 - g**2),
                    do * o * (1 - o),
                ],
                axis=1,
            )
            grads["Wx"] += x_emb.T @ dgates
            grads["Wh"] += h_prev.T @ dgates
            grads["b"] += dgates.sum(axis=0)
            dh_next = dgates @ p["Wh"].T
            np.add.at(grads["E"], tokens, dgates @ p["Wx"].T)
        return loss, grads

    # ---- training (Adam) -------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        lengths: np.ndarray,
        y: np.ndarray,
        epochs: int = 80,
        lr: float = 0.01,
    ) -> "LSTMClassifier":
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, epochs + 1):
            loss, grads = self.loss_and_grads(X, lengths, y)
            self.loss_history.append(loss)
            for k in self.params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                m_hat = m[k] / (1 - beta1**step)
                v_hat = v[k] / (1 - beta2**step)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return self
