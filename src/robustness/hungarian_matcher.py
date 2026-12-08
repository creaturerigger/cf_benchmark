"""Hungarian (optimal) CF matcher using the linear sum assignment algorithm."""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment

from src.robustness.base_matcher import BaseMatcher, MatchResult
from src.utils.constants import GeometricDistanceType


class HungarianCFMatcher(BaseMatcher):
    """Optimal 1-to-1 CF matching via the Hungarian algorithm.

    Uses ``scipy.optimize.linear_sum_assignment`` to find the minimum-cost
    bijective assignment between the original and the perturbed CF pool.

    When the pools have different sizes:
    - N <= M (fewer originals than perturbed CFs): scipy solves the
      rectangular N×M problem directly; each original is assigned a unique
      prime.
    - N > M (more originals than perturbed CFs): the M primes are
      optimally assigned to M originals; the remaining N-M originals fall
      back to nearest-neighbour matching (same prime may be reused).
    """

    def __init__(
        self,
        metric: GeometricDistanceType = GeometricDistanceType.L_2,
    ) -> None:
        self.metric = metric

    # ------------------------------------------------------------------
    def match(
        self,
        pool: torch.Tensor,
        perturbed_pool: torch.Tensor,
    ) -> MatchResult:
        """Match each CF in *pool* to a CF in *perturbed_pool*.

        Args:
            pool:           (N, D) tensor — original CF pool.
            perturbed_pool: (M, D) tensor — perturbed CF pool.

        Returns:
            MatchResult with one entry per row in *pool*.
        """
        n = pool.shape[0]
        m = perturbed_pool.shape[0]

        if m == 0:
            return MatchResult(
                original_indices=torch.arange(n, dtype=torch.long),
                prime_indices=torch.zeros(n, dtype=torch.long),
                distances=torch.zeros(n),
            )

        cost = self._pairwise_distances(pool, perturbed_pool)  # (N, M)

        # linear_sum_assignment handles rectangular cost matrices natively.
        row_ind, col_ind = linear_sum_assignment(cost.detach().numpy())

        if n <= m:
            # All originals receive a unique, optimally assigned prime.
            orig_idx = torch.tensor(row_ind, dtype=torch.long)
            prime_idx = torch.tensor(col_ind, dtype=torch.long)
            dists = cost[orig_idx, prime_idx]
            return MatchResult(
                original_indices=orig_idx,
                prime_indices=prime_idx,
                distances=dists,
            )

        # N > M: M originals get a unique prime via optimal assignment;
        # the remaining N-M originals fall back to nearest-neighbour.
        orig_idx_list: list[int] = list(row_ind)
        prime_idx_list: list[int] = list(col_ind)
        dist_list: list[float] = [
            float(cost[r, c]) for r, c in zip(row_ind, col_ind)
        ]

        matched_orig = set(row_ind)
        for i in range(n):
            if i in matched_orig:
                continue
            nearest_prime = int(cost[i].argmin())
            orig_idx_list.append(i)
            prime_idx_list.append(nearest_prime)
            dist_list.append(float(cost[i, nearest_prime]))

        # Sort by original index to keep consistent ordering.
        sorted_pairs = sorted(
            zip(orig_idx_list, prime_idx_list, dist_list),
            key=lambda t: t[0],
        )
        o, p, d = zip(*sorted_pairs)
        return MatchResult(
            original_indices=torch.tensor(list(o), dtype=torch.long),
            prime_indices=torch.tensor(list(p), dtype=torch.long),
            distances=torch.tensor(list(d)),
        )

    # ------------------------------------------------------------------
    def _pairwise_distances(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (N, M) pairwise distance matrix between rows of a and b."""
        if self.metric == GeometricDistanceType.L_1:
            return torch.cdist(a.float(), b.float(), p=1.0)
        elif self.metric == GeometricDistanceType.L_2:
            return torch.cdist(a.float(), b.float(), p=2.0)
        elif self.metric == GeometricDistanceType.L_INF:
            return torch.cdist(a.float(), b.float(), p=float("inf"))
        elif self.metric == GeometricDistanceType.COSINE:
            a_norm = a / (a.norm(dim=1, keepdim=True) + 1e-8)
            b_norm = b / (b.norm(dim=1, keepdim=True) + 1e-8)
            return 1.0 - a_norm @ b_norm.T
        else:
            raise ValueError(f"Unsupported matching metric: {self.metric}")
