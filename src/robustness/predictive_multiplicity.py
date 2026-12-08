"""Classic predictive-multiplicity metrics for a Rashomon set of models.

Implements the model-level (pre-explanation) multiplicity measures from
Marx, Calmon & Ustun, "Predictive Multiplicity in Classification" (ICML
2020): ambiguity and discrepancy, plus complementary score-based measures
(pairwise disagreement rate, predicted-score variance/range) that are
useful for continuous-score models. These operate directly on model
predictions and are independent of any downstream counterfactual method --
they quantify how much the Rashomon set disagrees on classification of the
same inputs, before any explanation is even generated.
"""

from __future__ import annotations

from typing import Sequence

import torch


def prediction_matrix(
    models: Sequence[torch.nn.Module], x: torch.Tensor, threshold: float = 0.5,
) -> torch.Tensor:
    """Return a ``(K, N)`` binary prediction matrix, one row per model."""
    preds = []
    with torch.no_grad():
        for model in models:
            model.eval()
            out = model(x)
            preds.append((out.squeeze(-1) > threshold).float())
    return torch.stack(preds)


def score_matrix(
    models: Sequence[torch.nn.Module], x: torch.Tensor,
) -> torch.Tensor:
    """Return a ``(K, N)`` matrix of raw predicted scores/probabilities."""
    scores = []
    with torch.no_grad():
        for model in models:
            model.eval()
            scores.append(model(x).squeeze(-1))
    return torch.stack(scores)


def ambiguity(preds: torch.Tensor, reference_idx: int = 0) -> float:
    """Fraction of samples for which at least one model disagrees with
    the reference model's prediction."""
    ref = preds[reference_idx]
    disagreement = (preds != ref.unsqueeze(0)).any(dim=0)
    return float(disagreement.float().mean())


def discrepancy(preds: torch.Tensor, reference_idx: int = 0) -> float:
    """Largest fraction of samples on which any single model in the set
    disagrees with the reference model."""
    ref = preds[reference_idx]
    per_model_disagreement = (preds != ref.unsqueeze(0)).float().mean(dim=1)
    return float(per_model_disagreement.max())


def pairwise_disagreement_rate(preds: torch.Tensor) -> float:
    """Mean, over all model pairs, of the fraction of samples on which the
    pair disagrees."""
    k = preds.shape[0]
    if k < 2:
        return 0.0
    total = 0.0
    n_pairs = 0
    for i in range(k):
        for j in range(i + 1, k):
            total += float((preds[i] != preds[j]).float().mean())
            n_pairs += 1
    return total / n_pairs


def score_variance(scores: torch.Tensor) -> torch.Tensor:
    """Per-sample variance of predicted scores across the Rashomon set,
    shape ``(N,)``."""
    return scores.var(dim=0, unbiased=False)


def viable_prediction_range(scores: torch.Tensor) -> torch.Tensor:
    """Per-sample ``max - min`` predicted score across the Rashomon set,
    shape ``(N,)``."""
    return scores.max(dim=0).values - scores.min(dim=0).values


def summarize(
    models: Sequence[torch.nn.Module],
    x: torch.Tensor,
    threshold: float = 0.5,
    reference_idx: int = 0,
) -> dict:
    """Compute all predictive-multiplicity metrics for a set of models on
    a shared batch of inputs ``x`` in one call."""
    preds = prediction_matrix(models, x, threshold=threshold)
    scores = score_matrix(models, x)
    return {
        "n_models": preds.shape[0],
        "n_samples": preds.shape[1],
        "ambiguity": ambiguity(preds, reference_idx),
        "discrepancy": discrepancy(preds, reference_idx),
        "pairwise_disagreement_rate": pairwise_disagreement_rate(preds),
        "mean_score_variance": float(score_variance(scores).mean()),
        "mean_viable_prediction_range": float(viable_prediction_range(scores).mean()),
    }
