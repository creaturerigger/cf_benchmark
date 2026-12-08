"""Counterfactual-explanation instability across a Rashomon set of models.

This is the CF-specific extension of model multiplicity: given several
models that are (near-)equally accurate, how much does the counterfactual
explanation for the *same* query change if a different model from the
Rashomon set had been deployed instead?

It reuses the exact geometric/intervention instability machinery already
validated for the input-perturbation robustness experiment
(:class:`~src.evaluation.experiment.RobustnessExperiment`) by treating each
*other* model's CF pool for a query as a "perturbed pool" of the reference
model's pool -- the matcher and distance metrics don't care whether the
two pools differ because of input noise or because of which model
generated them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from src.evaluation.experiment import RobustnessExperiment
from src.robustness.nearest_matcher import NearestCFMatcher
from src.robustness.score import CandidateObjectives
from src.utils.constants import GeometricDistanceType, InterventionDistanceType


@dataclass
class ModelPairResult:
    query_uuid: str
    base_seed: int
    compare_seeds: List[int]
    candidates: List[CandidateObjectives]
    pareto_front: List[CandidateObjectives]


class ModelMultiplicityExperiment:
    """Measures how much CF explanations change across models in a
    Rashomon set, for the same query."""

    def __init__(
        self,
        matcher: NearestCFMatcher,
        geometric_metric: GeometricDistanceType = GeometricDistanceType.L_1,
        intervention_metric: InterventionDistanceType = (
            InterventionDistanceType.JACCARD_INDEX
        ),
        encoded_cont_feature_indices: Optional[list[int]] = None,
        encoded_cat_feature_indices: Optional[List[List[int]]] = None,
    ) -> None:
        self._core = RobustnessExperiment(
            matcher=matcher,
            geometric_metric=geometric_metric,
            intervention_metric=intervention_metric,
            encoded_cont_feature_indices=encoded_cont_feature_indices,
            encoded_cat_feature_indices=encoded_cat_feature_indices,
        )

    def evaluate_query(
        self,
        query_uuid: str,
        base_seed: int,
        x: torch.Tensor,
        base_pool: torch.Tensor,
        compare_seeds: List[int],
        compare_pools: List[torch.Tensor],
    ) -> ModelPairResult:
        """Compare the reference model's CF pool against every other
        model's CF pool for the same query."""
        qr = self._core.evaluate_query(
            query_uuid=query_uuid,
            sigma=base_seed,
            x=x,
            pool=base_pool,
            perturbed_queries=[x] * len(compare_pools),
            perturbed_pools=compare_pools,
        )
        return ModelPairResult(
            query_uuid=qr.query_uuid,
            base_seed=base_seed,
            compare_seeds=list(compare_seeds),
            candidates=qr.candidates,
            pareto_front=qr.pareto_front,
        )

    def run(self, queries: dict, base_seed: int) -> List[ModelPairResult]:
        """Run evaluation across all query UUIDs.

        Args:
            queries: mapping of query_uuid to a dict with keys:
                - "x": original query tensor
                - "pool": reference (base_seed) model's CF pool tensor
                - "compare_seeds": list of seeds for the other models
                - "compare_pools": matching list of their CF pool tensors
            base_seed: seed identifying the reference model.
        """
        results = []
        for query_uuid, data in queries.items():
            results.append(self.evaluate_query(
                query_uuid=query_uuid,
                base_seed=base_seed,
                x=data["x"],
                base_pool=data["pool"],
                compare_seeds=data["compare_seeds"],
                compare_pools=data["compare_pools"],
            ))
        return results

    def to_records(self, results: List[ModelPairResult]) -> list[dict]:
        """Flatten results into a list of dicts for downstream aggregation."""
        records = []
        for r in results:
            pareto_indices = {c.cf_index for c in r.pareto_front}
            for c in r.candidates:
                records.append({
                    "query_uuid": c.query_uuid,
                    "cf_index": c.cf_index,
                    "base_seed": r.base_seed,
                    "n_compare_models": len(r.compare_seeds),
                    "proximity": c.proximity,
                    "model_instability": c.geometric_instability,
                    "model_intervention_instability": c.intervention_instability,
                    "is_pareto_optimal": c.cf_index in pareto_indices,
                })
        return records
