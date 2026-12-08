from __future__ import annotations
from abc import ABC, abstractmethod
import torch
from dataclasses import dataclass


@dataclass
class MatchResult:
    """Holds index-aligned matched pairs within one query_uuid group."""
    original_indices: torch.Tensor   # (M,) indices into original pool
    prime_indices: torch.Tensor      # (M,) indices into prime pool
    distances: torch.Tensor          # (M,) distance of each matched pair


class BaseMatcher(ABC):
    """Abstract base for input matching algorithms.
    """
    @abstractmethod
    def match(self, pool: torch.Tensor,
              perturbed_pool: torch.Tensor) -> MatchResult:
        """
        Abstract method that is required to be implemented
        to perform the actual matching operation on the pool
        and the perturbed pool.
        """
      