#!/usr/bin/env python
"""Re-evaluate saved CF pools with greedy and Hungarian matchers.

Loads pre-built original and perturbed CF pools from disk (no CF generation),
runs both NearestCFMatcher (greedy) and HungarianCFMatcher, and writes results
to:
  results/matcher_comparison/<method>/greedy/
  results/matcher_comparison/<method>/hungarian/

Each perturbed query row (from <dataset>_perturbed_queries.csv) is treated as
one perturbation; the full aggregate perturbed CF pool (all CFs under the same
query_id in <dataset>_perturbed_cfs.csv) is used as the perturbed pool for
every perturbation. This allows a fair side-by-side comparison of the two
matching strategies on identical data without re-running CF generation.

Usage:
    python -m scripts.reeval_matcher
    python -m scripts.reeval_matcher --methods dice moc --datasets adult compas
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import torch

from src.data.data_module import load_dataset
from src.data.preprocessing.py_dataset import PYTDataset
from src.data.preprocessing.transform import CFMethodSpec, Transformer
from src.evaluation.aggregator import ResultsAggregator
from src.evaluation.experiment import RobustnessExperiment
from src.evaluation.plotting import generate_all_figures, save_raw_records, save_tables
from src.evaluation.stability_curve import StabilityCurveBuilder
from src.models.pytorch_classifier import PYTModel
from src.robustness.hungarian_matcher import HungarianCFMatcher
from src.robustness.nearest_matcher import NearestCFMatcher
from src.utils.config_loader import load_config
from src.utils.constants import (
    DefaultPaths,
    GeometricDistanceType,
    InterventionDistanceType,
)
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

METHODS = ["dice", "nice", "moc", "lore"]
DATASETS = ["adult", "compas", "german", "heloc", "diabetes", "lending"]
SEED = 42

# Sigma label assigned to all records produced from the aggregate pool.
# Matches the middle value of the original σ ∈ {0.03, 0.05, 0.07} sweep.
SIGMA_LABEL = 0.05

MATCHERS = {
    "greedy": NearestCFMatcher(metric=GeometricDistanceType.L_2, allow_many_to_one=True),
    "hungarian": HungarianCFMatcher(metric=GeometricDistanceType.L_2),
}


def _output_dir(method: str, matcher_name: str) -> DefaultPaths:
    """Return paths scoped to results/matcher_comparison/<method>/<matcher>."""
    base = Path("results") / "matcher_comparison" / method / matcher_name
    return DefaultPaths(
        poolPath=DefaultPaths.for_method(method).poolPath,   # reuse existing pools
        modelsPath=Path("results") / "models",
        figuresPath=base / "figures",
        rawPath=base / "raw",
        tablesPath=base / "tables",
        logsPath=base / "logs",
    )


def _load_transformer(cfg: dict, dataset_name: str, method: str) -> Transformer:
    """Fit a Transformer from the training split of the dataset."""
    df = load_dataset(cfg)
    target = cfg["specs"]["target"]
    feat_cols = [c for c in df.columns if c != target]

    numerical_cols = df[feat_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feat_cols if c not in numerical_cols]

    pyt_ds_train = PYTDataset(
        dataframe=df,
        target_column=target,
        test_size=0.2,
        train=True,
    )
    spec = CFMethodSpec(
        name=method,
        continuous_features=numerical_cols,
        categorical_features=categorical_cols,
        target_column=target,
    )
    transformer = Transformer(spec)
    transformer.fit(pyt_ds_train.train_dataset_df)
    return transformer


def _load_pool_tensors(
    pool_csv: Path,
    queries_csv: Path,
    transformer: Transformer,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Load original query tensors and CF pool tensors from CSV.

    Returns:
        (query_tensors, pool_tensors) — both keyed by query_id.
    """
    if not pool_csv.is_file() or not queries_csv.is_file():
        return {}, {}

    cfs_df = pd.read_csv(pool_csv)
    queries_df = pd.read_csv(queries_csv)

    feat_cols = [c for c in cfs_df.columns if c != "query_id"]
    q_feat_cols = [c for c in queries_df.columns if c != "query_id"]

    query_tensors: dict[str, torch.Tensor] = {}
    pool_tensors: dict[str, torch.Tensor] = {}

    for qid in queries_df["query_id"].unique():
        q_rows = queries_df[queries_df["query_id"] == qid]
        if len(q_rows) == 0:
            continue
        # Use the first matching row as the canonical query.
        q_tensor = transformer.transform(q_rows[q_feat_cols].iloc[[0]])
        query_tensors[qid] = q_tensor.squeeze(0)

        cf_rows = cfs_df[cfs_df["query_id"] == qid]
        if len(cf_rows) == 0:
            pool_tensors[qid] = torch.empty(0, q_tensor.shape[-1])
        else:
            pool_tensors[qid] = transformer.transform(cf_rows[feat_cols])

    return query_tensors, pool_tensors


def _load_perturbed(
    perturbed_cfs_csv: Path,
    perturbed_queries_csv: Path,
    transformer: Transformer,
    query_ids: list[str],
) -> dict[str, dict]:
    """Load perturbed query tensors and the aggregate perturbed CF pool.

    Each row in perturbed_queries_csv is treated as a separate perturbation.
    All CFs under a given query_id are used as the shared perturbed pool for
    every perturbation of that query.

    Returns:
        {query_id: {"perturbed_queries": [...], "perturbed_pools": [...]}}
    """
    if not perturbed_cfs_csv.is_file() or not perturbed_queries_csv.is_file():
        return {}

    pcfs_df = pd.read_csv(perturbed_cfs_csv)
    pq_df = pd.read_csv(perturbed_queries_csv)

    cf_feat_cols = [c for c in pcfs_df.columns if c != "query_id"]
    q_feat_cols = [c for c in pq_df.columns if c != "query_id"]

    result: dict[str, dict] = {}

    for qid in query_ids:
        pq_rows = pq_df[pq_df["query_id"] == qid]
        pcf_rows = pcfs_df[pcfs_df["query_id"] == qid]

        if len(pq_rows) == 0:
            result[qid] = {"perturbed_queries": [], "perturbed_pools": []}
            continue

        # One tensor per perturbed query row.
        perturbed_queries = [
            transformer.transform(pq_rows[q_feat_cols].iloc[[i]]).squeeze(0)
            for i in range(len(pq_rows))
        ]

        # Aggregate perturbed CF pool — shared across all perturbations.
        if len(pcf_rows) == 0:
            agg_pool = torch.empty(0, perturbed_queries[0].shape[-1])
        else:
            agg_pool = transformer.transform(pcf_rows[cf_feat_cols])

        # Each perturbation uses the same aggregate pool.
        perturbed_pools = [agg_pool] * len(perturbed_queries)

        result[qid] = {
            "perturbed_queries": perturbed_queries,
            "perturbed_pools": perturbed_pools,
        }

    return result


def run_for_method_dataset(
    method: str,
    dataset_name: str,
) -> None:
    """Re-evaluate both matchers for one (method, dataset) pair."""
    logger.info("=== %s × %s ===", method, dataset_name)

    set_seed(SEED)
    cfg = load_config(
        dataset=dataset_name,
        model="pytorch_classifier",
        cf_method=method,
        experiment="robustness_experiment",
    )

    robustness_cfg = cfg.get("robustness", {})
    geo_metric = GeometricDistanceType.from_name(
        robustness_cfg.get("geometric_metric", "l2")
    )
    int_metric = InterventionDistanceType(
        robustness_cfg.get("intervention_metric", "jaccard_index")
    )

    # ── Data & transformer ────────────────────────────────────────────
    logger.info("Loading data and fitting transformer …")
    transformer = _load_transformer(cfg, dataset_name, method)

    # ── Model ─────────────────────────────────────────────────────────
    method_paths = DefaultPaths.for_method(method)
    model_path = method_paths.modelsPath / dataset_name / "model.pt"
    if not model_path.is_file():
        logger.warning("Model not found at %s — skipping %s × %s", model_path, method, dataset_name)
        return
    logger.info("Loading model from %s", model_path)

    # ── Original pools ────────────────────────────────────────────────
    pool_dir = method_paths.poolPath / dataset_name
    orig_cfs_csv = pool_dir / f"{dataset_name}_original_cfs.csv"
    orig_queries_csv = pool_dir / f"{dataset_name}_original_queries.csv"

    if not orig_cfs_csv.is_file():
        logger.warning("Original CFs not found at %s — skipping", orig_cfs_csv)
        return

    logger.info("Loading original pools …")
    query_tensors, original_pools = _load_pool_tensors(
        orig_cfs_csv, orig_queries_csv, transformer
    )
    query_ids = list(original_pools.keys())
    logger.info("  %d queries loaded", len(query_ids))

    # ── Perturbed pools ───────────────────────────────────────────────
    pert_cfs_csv = pool_dir / f"{dataset_name}_perturbed_cfs.csv"
    pert_queries_csv = pool_dir / f"{dataset_name}_perturbed_queries.csv"

    logger.info("Loading perturbed pools …")
    perturbed_data = _load_perturbed(
        pert_cfs_csv, pert_queries_csv, transformer, query_ids
    )

    # ── Evaluate with each matcher ────────────────────────────────────
    for matcher_name, matcher in MATCHERS.items():
        logger.info("  Running matcher: %s", matcher_name)

        experiment = RobustnessExperiment(
            matcher=matcher,
            geometric_metric=geo_metric,
            intervention_metric=int_metric,
            encoded_cont_feature_indices=transformer.encoded_continuous_feature_indices,
            encoded_cat_feature_indices=transformer.encoded_categorical_feature_indices,
        )

        queries_input: dict = {}
        for qid in query_ids:
            if qid not in original_pools or original_pools[qid].shape[0] == 0:
                continue
            if qid not in query_tensors:
                continue
            pdata = perturbed_data.get(qid, {"perturbed_queries": [], "perturbed_pools": []})
            queries_input[qid] = {
                "x": query_tensors[qid],
                "pool": original_pools[qid],
                **pdata,
            }

        results = experiment.run(queries_input, sigma=SIGMA_LABEL)
        records = experiment.to_records(results)

        if not records:
            logger.warning("  No records produced for %s × %s with %s", method, dataset_name, matcher_name)
            continue

        # Aggregation
        agg = ResultsAggregator()
        tables = {
            "candidate_level": agg.aggregate_candidate_level(records),
            "query_level": agg.aggregate_query_level(records),
            "pareto_only": agg.aggregate_pareto_only(records),
            "by_sigma": agg.aggregate_by_sigma(records),
            "by_dataset": agg.aggregate_by_dataset({dataset_name: records}),
        }
        sigma_agg = tables["by_sigma"]

        # Stability curve & AUC (single sigma → degenerate curve, AUC=0)
        stability: dict = {}
        if not sigma_agg.empty and len(sigma_agg) >= 2:
            builder = StabilityCurveBuilder()
            curve = builder.build(sigma_agg)
            auc = builder.compute_auc(curve)
            stability = {"curve": curve, **auc}

        # Output paths
        out = _output_dir(method, matcher_name)
        save_raw_records(records, dataset_name, out_dir=out.rawPath)
        save_tables(tables, dataset_name, out_dir=out.tablesPath)
        generate_all_figures(
            records, tables, stability, dataset_name,
            save=True, out_dir=out.figuresPath,
        )

        # Summary log
        df = pd.DataFrame(records)
        logger.info(
            "    %s | n=%d | prox=%.4f | geo=%.4f | int=%.4f",
            matcher_name,
            len(df),
            df["proximity"].mean(),
            df["geometric_instability"].mean(),
            df["intervention_instability"].mean(),
        )

    logger.info("  Done: %s × %s", method, dataset_name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-evaluate saved pools with greedy and Hungarian matchers."
    )
    parser.add_argument(
        "--methods", nargs="+", default=METHODS,
        choices=METHODS, metavar="METHOD",
        help="CF methods to evaluate (default: all).",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=DATASETS,
        choices=DATASETS, metavar="DATASET",
        help="Datasets to evaluate (default: all).",
    )
    args = parser.parse_args()

    combos = [(m, d) for m in args.methods for d in args.datasets]
    logger.info("Re-evaluating %d (method × dataset) combinations …", len(combos))

    for method, dataset in combos:
        pool_dir = DefaultPaths.for_method(method).poolPath / dataset
        if not (pool_dir / f"{dataset}_original_cfs.csv").is_file():
            logger.info("Skipping %s × %s — no pool on disk", method, dataset)
            continue
        try:
            run_for_method_dataset(method, dataset)
        except Exception as exc:
            logger.error("FAILED %s × %s: %s", method, dataset, exc, exc_info=True)

    logger.info("Finished. Results written to results/matcher_comparison/")


if __name__ == "__main__":
    main()
