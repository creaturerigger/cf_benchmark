"""Aggregation for model-multiplicity CF-instability records.

Mirrors :class:`~src.evaluation.aggregator.ResultsAggregator`, but groups
by query only (there is no sigma sweep here -- every record already
averages a query's CF pool against every other model in the Rashomon
set).
"""

from __future__ import annotations

import pandas as pd


class MultiplicityAggregator:
    """Transforms raw model-multiplicity records into summary tables."""

    METRIC_COLS = [
        "proximity",
        "model_instability",
        "model_intervention_instability",
    ]

    def to_dataframe(self, records: list[dict]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(
                columns=["query_uuid", "cf_index", "base_seed"] + self.METRIC_COLS + ["is_pareto_optimal"],
            )
        return pd.DataFrame(records)

    def aggregate_query_level(self, records: list[dict]) -> pd.DataFrame:
        """Mean metrics per query_uuid across all candidates."""
        df = self.to_dataframe(records)
        if df.empty:
            return pd.DataFrame(columns=["query_uuid"] + self.METRIC_COLS)
        return (
            df.groupby("query_uuid")[self.METRIC_COLS]
            .mean()
            .reset_index()
        )

    def aggregate_pareto_only(self, records: list[dict]) -> pd.DataFrame:
        """Mean metrics computed only over Pareto-optimal candidates."""
        df = self.to_dataframe(records)
        if df.empty:
            return pd.DataFrame(columns=["query_uuid"] + self.METRIC_COLS)
        pareto = df[df["is_pareto_optimal"] == True]  # noqa: E712
        if pareto.empty:
            return pd.DataFrame(columns=["query_uuid"] + self.METRIC_COLS)
        return (
            pareto.groupby("query_uuid")[self.METRIC_COLS]
            .mean()
            .reset_index()
        )

    def aggregate_overall(self, records: list[dict]) -> pd.DataFrame:
        """Single-row summary across all queries/candidates."""
        df = self.to_dataframe(records)
        if df.empty:
            return pd.DataFrame(columns=self.METRIC_COLS)
        return df[self.METRIC_COLS].mean().to_frame().T
