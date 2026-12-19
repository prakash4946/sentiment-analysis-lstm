# Sentiment Analysis — LSTM from Scratch

An LSTM sequence classifier implemented in numpy — embeddings, all
four gates, and the classification readout trained end-to-end by
backpropagation through time (BPTT) with Adam. Nothing is frozen and
no ML framework is used.

## Problem

Classify sentence sentiment where word *order* matters: "not good"
is negative and "not bad" is positive, but a bag-of-words model sees
the same unordered tokens in both. An LSTM's cell state can carry
the negation forward to the adjective it modifies.

## Approach

- **Data (synthetic, honestly labelled):** 1,800 templated sentences
  (vocabulary 45 words) combining a noun, optional intensifier,
  optional negation (~35% of sentences), and a polar adjective, plus
  occasional neutral distractor clauses. Labels flip under negation
  by construction.
- **Model:** embedding dim 16 → LSTM hidden dim 24 (input/forget/
  candidate/output gates, forget bias initialised to 1) → linear
  softmax readout on the final hidden state. Full BPTT gradients are
  derived by hand and verified against finite differences in the
  test suite; training is full-batch Adam for 80 epochs.
- **Baseline:** logistic regression on token counts (bag of words),
  which is order-blind by construction.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

## Results (actual run, seed 42 — see `results.json`)

| Model | Test accuracy | Test F1 | Accuracy on negated sentences |
|---|---|---|---|
| LSTM | **1.000** | **1.000** | **1.000** (150 sentences) |
| Bag of words | 0.656 | 0.667 | 0.080 |

Confusion counts for the LSTM: TP 220, FP 0, FN 0, TN 230. The
bag-of-words baseline is not merely weak on negation, it is
systematically wrong (8% — far below chance), because "not" carries
no polarity on its own in a count vector. Example predictions
(including "the meal was not terrible" → positive) are in
`results.json`.

Perfect accuracy here means the templated task is fully learnable,
not that sentiment analysis is solved — see limitations.

## Limitations

- Templated synthetic sentences with a 45-word vocabulary are
  trivially separable compared with real reviews: no sarcasm, idiom,
  mixed sentiment, misspellings, or long-range dependencies.
- Scale-up path: a real corpus (e.g. IMDb/SST-2), subword
  tokenisation, pretrained embeddings or a pretrained transformer,
  mini-batch training with gradient clipping, and regularisation —
  realistically in PyTorch rather than hand-written numpy BPTT,
  which is slow and error-prone at scale.
- Single seed, single split; no hyperparameter search.
