from __future__ import annotations

import torch

from src.perturbations.base_perturbation import BasePerturbation


class ChebyshevPerturbation(BasePerturbation):
    """Sparse single-feature noise bounded by the Chebyshev (L∞) norm.

    Continuous: exactly one continuous feature, chosen uniformly at
        random, is shifted by ±ε (random sign); all other continuous
        features are left untouched, clamped to [0, 1]. This yields
        ‖x̃_cont - x_cont‖_∞ = ε exactly, unlike GaussianPerturbation
        (dense, N(0, σ²) per feature) or UniformPerturbation (dense,
        U(-ε, ε) per feature). It models a single corrupted/erroneous
        field rather than diffuse noise across all features.
    Categorical: for each one-hot group, with probability ``cat_prob``
        the active category is replaced by a uniformly random category
        from the same group.  Default ``cat_prob = epsilon`` so a single
        ε knob controls both perturbation strengths.

    Args:
        epsilon: magnitude of the single-feature shift.
        continuous_indices: indices of continuous columns to draw the
            perturbed feature from. If ``None`` all columns are treated
            as continuous.
        categorical_groups: list of index-lists, one per categorical
            feature.  Each inner list contains the tensor column
            indices for that feature's one-hot encoding.
            If ``None`` categorical columns are left unchanged.
        cat_prob: probability of re-sampling each categorical group.
            Defaults to ``None`` which uses ``epsilon`` (clamped to [0, 1]).
        clamp_min: lower clamp bound (default 0.0).
        clamp_max: upper clamp bound (default 1.0).
    """

    def __init__(
        self,
        epsilon: float,
        continuous_indices: list[int] | None = None,
        categorical_groups: list[list[int]] | None = None,
        cat_prob: float | None = None,
        clamp_min: float = 0.0,
        clamp_max: float = 1.0,
    ) -> None:
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        self.epsilon = epsilon
        self.continuous_indices = continuous_indices
        self.categorical_groups = categorical_groups
        self.cat_prob = cat_prob if cat_prob is not None else \
            min(max(epsilon, 0.0), 1.0)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x_prime = x.clone()

        # ── Continuous perturbation: shift a single random feature ───
        idx = (
            self.continuous_indices
            if self.continuous_indices is not None
            else list(range(x.shape[-1]))
        )
        if idx and self.epsilon > 0:
            chosen = idx[int(torch.randint(0, len(idx), (1,)).item())]
            sign = 1.0 if torch.rand(1).item() < 0.5 else -1.0
            x_prime[..., chosen] = (
                x_prime[..., chosen] + sign * self.epsilon
            ).clamp(self.clamp_min, self.clamp_max)

        # ── Categorical perturbation (one-hot re-sampling) ───
        if self.categorical_groups and self.cat_prob > 0:
            x_prime = self.resample_categorical_groups(
                x_prime, self.categorical_groups, self.cat_prob,
            )

        return x_prime
