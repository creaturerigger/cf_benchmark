from __future__ import annotations

import torch
from src.utils.constants import GeometricDistanceType
from base_matcher import BaseMatcher, MatchResult

class HungarianCFMatcher(BaseMatcher):
    
    def __init__(self, metric: GeometricDistanceType = GeometricDistanceType.L_2,
                 allow_many_to_one: bool = True) -> None:
        self.metric = metric
        self.allow_many_to_one = allow_many_to_one

    def match(self, pool: torch.Tensor, perturbed_pool: torch.Tensor) -> MatchResult:
        """
        
        """
        return super().match(pool, perturbed_pool)
