"""End-to-end model-multiplicity experiment pipeline.

Complements ``src/orchestration/prefect_flow.py::run_pipeline`` (which
sweeps input perturbations against a single fixed model) with a second,
orthogonal sweep: fixing the query/perturbation and varying the *model*
across an epsilon-Rashomon set of near-equally-accurate classifiers.

Two families of results are produced:

1. **Predictive multiplicity** (model-level, pre-explanation): ambiguity,
   discrepancy, pairwise disagreement rate and score variance/range across
   the Rashomon set's raw predictions on the test set
   (:mod:`src.robustness.predictive_multiplicity`).
2. **CF (counterfactual) multiplicity**: how much the *counterfactual
   explanation* for the same query changes depending on which model in the
   Rashomon set produced it, measured with the same
   geometric/intervention instability machinery used for the sigma-sweep
   robustness experiment (:mod:`src.evaluation.multiplicity_experiment`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from prefect import flow

from src.data.preprocessing.transform import CFMethodSpec, Transformer
from src.cf_methods.registry import create_method
from src.evaluation.multiplicity_aggregator import MultiplicityAggregator
from src.evaluation.multiplicity_experiment import ModelMultiplicityExperiment
from src.models.model_set import ModelEntry, select_rashomon_set, train_or_load_model_set
from src.orchestration.prefect_flow import StageTimer
from src.orchestration.tasks import load_and_prepare_data
from src.pool.pool_builder import CFPoolBuilder
from src.robustness.nearest_matcher import NearestCFMatcher
from src.robustness.predictive_multiplicity import summarize as summarize_predictive_multiplicity
from src.utils.config_loader import load_config
from src.utils.constants import DefaultPaths, GeometricDistanceType, InterventionDistanceType
from src.utils.logger import ExperimentLogger
from src.utils.seed import set_seed


logger = logging.getLogger(__name__)

DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def _method_train_df(cfg: dict, data: dict, base_seed: int) -> pd.DataFrame:
    """Training frame handed to the CF method, subsampled if the config caps it."""
    train_df = data["train_dataset"].train_dataset_df
    max_samples = cfg.get("method", {}).get("data_max_samples")
    if max_samples and len(train_df) > max_samples:
        cat_cols = data["categorical_cols"]
        if cat_cols:
            from src.data.preprocessing.py_dataset import _stratified_subsample
            return _stratified_subsample(train_df, cat_cols, max_samples, base_seed)
        return train_df.sample(n=max_samples, random_state=base_seed)
    return train_df


def _build_model_pools(
    rashomon_entries: list[ModelEntry],
    cfg: dict,
    train_df_for_method: pd.DataFrame,
    target_column: str,
    numerical_cols: list[str],
    query_instances: pd.DataFrame,
    transformer: Transformer,
    pool_cfg: dict,
    dataset_name: str,
    pool_base_path: Path,
    n_encoded: int,
) -> tuple[list[str], dict[int, dict[str, torch.Tensor]]]:
    """Build one CF pool per model in the Rashomon set, for the same
    fixed set of queries, using stable query IDs so pools can be matched
    across models."""
    stable_query_ids = [f"query_{idx}" for idx in range(len(query_instances))]
    pools_by_seed: dict[int, dict[str, torch.Tensor]] = {}

    for entry in rashomon_entries:
        cf_method = create_method(
            cfg, entry.model, train_df_for_method, target_column, numerical_cols,
        )
        model_pool_dir = pool_base_path / "rashomon" / f"seed_{entry.seed}"
        builder = CFPoolBuilder(
            cf_method=cf_method,
            runs=pool_cfg.get("runs", 15),
            per_run=pool_cfg.get("per_run", 5),
            ds_name=dataset_name,
            perturbed=False,
            pool_path=model_pool_dir,
        )

        pools: dict[str, torch.Tensor] = {}
        for idx, qid in enumerate(stable_query_ids):
            row = query_instances.iloc[[idx]]
            _qid, gen_df = builder.build(row, query_id=qid)
            if len(gen_df) > 0:
                feature_cols = [c for c in gen_df.columns if c != "query_id"]
                pools[qid] = transformer.transform(gen_df[feature_cols])
            else:
                pools[qid] = torch.empty(0, n_encoded)

        pools_by_seed[entry.seed] = pools
        logger.info(
            "Built CF pool for model seed=%d (%d queries)", entry.seed, len(stable_query_ids),
        )

    return stable_query_ids, pools_by_seed


@flow(name="model_multiplicity_pipeline")
def run_multiplicity_pipeline(
    dataset_name: str,
    model_name: str = "pytorch_classifier",
    cf_method_name: str = "dice",
    experiment_name: str = "model_multiplicity_experiment",
    seeds: list[int] | None = None,
    epsilon: float = 0.02,
    base_seed: int | None = None,
    n_queries: int = 20,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the model-multiplicity experiment for one (dataset, CF method).

    Args:
        dataset_name: config name for the dataset (e.g. "adult").
        model_name: config name for the model architecture.
        cf_method_name: config name for the CF method.
        experiment_name: config name for the experiment
                         (defaults to ``model_multiplicity_experiment``).
        seeds: seeds used to train/load the candidate Rashomon set. If
               ``None``, uses ``multiplicity.seeds`` from the experiment
               config, falling back to ``DEFAULT_SEEDS``.
        epsilon: max test-accuracy gap (vs. the best model) for a model to
                 be included in the Rashomon set.
        base_seed: seed of the reference model that other models are
                   compared against. Defaults to ``seeds[0]``.
        n_queries: number of test instances to evaluate.
        overrides: optional dict to override config values.

    Returns:
        Dict with keys: ``predictive_multiplicity``, ``model_set``,
        ``rashomon_seeds``, ``records``, ``tables``, ``timing``.
    """
    timer = StageTimer()

    cfg = load_config(
        dataset=dataset_name,
        model=model_name,
        cf_method=cf_method_name,
        experiment=experiment_name,
    )
    if overrides:
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val

    multiplicity_cfg = cfg.get("multiplicity", {})
    seeds = list(seeds) if seeds else list(multiplicity_cfg.get("seeds", DEFAULT_SEEDS))
    base_seed = (
        base_seed if base_seed is not None
        else int(multiplicity_cfg.get("base_seed", seeds[0]))
    )
    if epsilon is None:
        epsilon = multiplicity_cfg.get("epsilon", 0.02)

    set_seed(base_seed)

    paths = DefaultPaths.for_method(cf_method_name)
    exp_logger = ExperimentLogger(
        f"{dataset_name}_{cf_method_name}_multiplicity",
        logs_dir=paths.logsPath,
    )
    exp_logger.log_config(cfg)

    target_column = cfg["specs"]["target"]
    pool_cfg = cfg.get("pool", {"runs": 15, "per_run": 5})
    robustness_cfg = cfg.get("robustness", {})

    # ── 1. Data loading ──────────────────────────────────────
    timer.start("data_loading")
    logger.info("Loading dataset: %s", dataset_name)
    data = load_and_prepare_data(dataset_cfg=cfg, target_column=target_column)
    elapsed = timer.stop()
    logger.info("Data loading took %.2fs", elapsed)

    # ── 2. Rashomon model set (train or load per seed) ───────
    timer.start("model_set_training")
    model_dir = paths.modelsPath / dataset_name
    training_cfg = cfg.get("training", {})
    entries = train_or_load_model_set(
        train_dataset=data["train_dataset"],
        test_dataset=data["test_dataset"],
        model_cfg=cfg,
        training_cfg=training_cfg,
        model_dir=model_dir,
        seeds=seeds,
        batch_size=training_cfg.get("batch_size", 64),
    )
    rashomon_entries = select_rashomon_set(entries, epsilon=epsilon)

    seed_to_entry = {e.seed: e for e in entries}
    if base_seed not in {e.seed for e in rashomon_entries}:
        # The reference model must always be part of the comparison set,
        # even if it happens to fall outside the epsilon band (e.g. it is
        # the single best model and epsilon is very small).
        rashomon_entries = [seed_to_entry[base_seed]] + [
            e for e in rashomon_entries if e.seed != base_seed
        ]
    elapsed = timer.stop()
    logger.info(
        "Rashomon set: %d/%d models within epsilon=%.4f (accuracies=%s)",
        len(rashomon_entries), len(entries), epsilon,
        {e.seed: e.test_accuracy for e in entries},
    )

    # ── 3. Predictive multiplicity (raw model predictions) ───
    timer.start("predictive_multiplicity")
    test_x = data["test_dataset"].test_features_tensor[:, :-1]
    models_ordered = [e.model for e in rashomon_entries]
    reference_position = [e.seed for e in rashomon_entries].index(base_seed)
    pm_summary = summarize_predictive_multiplicity(
        models_ordered, test_x, reference_idx=reference_position,
    )
    pm_summary["base_seed"] = base_seed
    pm_summary["seeds"] = [e.seed for e in rashomon_entries]
    elapsed = timer.stop()
    logger.info("Predictive multiplicity: %s", pm_summary)

    # ── 4. Data transformation ───────────────────────────────
    spec = CFMethodSpec(
        name=cf_method_name,
        continuous_features=data["numerical_cols"],
        categorical_features=data["categorical_cols"],
        target_column=target_column,
    )
    transformer = Transformer(spec)
    train_df = data["train_dataset"].train_dataset_df
    transformer.fit(train_df)

    test_df = data["test_dataset"].test_dataset_df
    query_instances = test_df.drop(columns=[target_column]).head(n_queries)
    n_encoded = (
        len(transformer.encoded_continuous_feature_indices)
        + sum(len(g) for g in transformer.encoded_categorical_feature_indices)
    )

    train_df_for_method = _method_train_df(cfg, data, base_seed)

    # ── 5. Build one CF pool per model (same queries) ────────
    timer.start("model_pools")
    query_ids, pools_by_seed = _build_model_pools(
        rashomon_entries=rashomon_entries,
        cfg=cfg,
        train_df_for_method=train_df_for_method,
        target_column=target_column,
        numerical_cols=data["numerical_cols"],
        query_instances=query_instances,
        transformer=transformer,
        pool_cfg=pool_cfg,
        dataset_name=dataset_name,
        pool_base_path=paths.poolPath,
        n_encoded=n_encoded,
    )
    elapsed = timer.stop()
    logger.info("Model pool building took %.2fs", elapsed)

    # ── 6. CF-explanation instability across models ──────────
    timer.start("model_multiplicity_evaluation")
    geo_metric = GeometricDistanceType.from_name(
        robustness_cfg.get("geometric_metric", "l2"),
    )
    int_metric = InterventionDistanceType(
        robustness_cfg.get("intervention_metric", "jaccard_index"),
    )
    mm_experiment = ModelMultiplicityExperiment(
        matcher=NearestCFMatcher(metric=geo_metric),
        geometric_metric=geo_metric,
        intervention_metric=int_metric,
        encoded_cont_feature_indices=transformer.encoded_continuous_feature_indices,
        encoded_cat_feature_indices=transformer.encoded_categorical_feature_indices,
    )

    compare_seeds = [e.seed for e in rashomon_entries if e.seed != base_seed]
    queries_payload: dict[str, dict] = {}
    for idx, qid in enumerate(query_ids):
        row = query_instances.iloc[[idx]]
        x_tensor = transformer.transform(row).squeeze(0)
        queries_payload[qid] = {
            "x": x_tensor,
            "pool": pools_by_seed[base_seed][qid],
            "compare_seeds": compare_seeds,
            "compare_pools": [pools_by_seed[s][qid] for s in compare_seeds],
        }

    mm_results = mm_experiment.run(queries_payload, base_seed=base_seed)
    mm_records = mm_experiment.to_records(mm_results)
    elapsed = timer.stop()
    logger.info("Model-multiplicity evaluation took %.2fs", elapsed)

    # ── 7. Aggregation + save artefacts ───────────────────────
    timer.start("save_artefacts")
    mm_agg = MultiplicityAggregator()
    mm_tables = {
        "query_level": mm_agg.aggregate_query_level(mm_records),
        "pareto_only": mm_agg.aggregate_pareto_only(mm_records),
        "overall": mm_agg.aggregate_overall(mm_records),
    }

    out_dir = paths.multiplicityPath / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mm_records).to_csv(
        out_dir / f"{dataset_name}_model_multiplicity_records.csv", index=False,
    )
    for name, table_df in mm_tables.items():
        table_df.to_csv(out_dir / f"{dataset_name}_model_multiplicity_{name}.csv", index=False)

    model_set_summary = pd.DataFrame([
        {
            "seed": e.seed, "test_accuracy": e.test_accuracy,
            "test_loss": e.test_loss, "in_rashomon_set": e.in_rashomon_set,
        }
        for e in entries
    ])
    model_set_summary.to_csv(out_dir / f"{dataset_name}_model_set_summary.csv", index=False)
    pd.DataFrame([pm_summary]).to_csv(
        out_dir / f"{dataset_name}_predictive_multiplicity_summary.csv", index=False,
    )
    elapsed = timer.stop()
    logger.info("Saved model-multiplicity artefacts to %s (%.2fs)", out_dir, elapsed)

    return {
        "predictive_multiplicity": pm_summary,
        "model_set": entries,
        "rashomon_seeds": [e.seed for e in rashomon_entries],
        "records": mm_records,
        "tables": mm_tables,
        "timing": timer.records,
    }


@flow(name="generator_noise_control_pipeline")
def run_generator_noise_control(
    dataset_name: str,
    model_name: str = "pytorch_classifier",
    cf_method_name: str = "dice",
    experiment_name: str = "model_multiplicity_experiment",
    base_seed: int | None = None,
    n_queries: int = 20,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Noise-floor control for the model-multiplicity experiment.

    Builds two independent CF pools from the *same* reference model and
    measures their instability with the exact metric used for model swaps.
    Any non-zero value is CF-generator randomness, not model multiplicity.
    """
    cfg = load_config(
        dataset=dataset_name,
        model=model_name,
        cf_method=cf_method_name,
        experiment=experiment_name,
    )
    if overrides:
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val

    multiplicity_cfg = cfg.get("multiplicity", {})
    seeds = list(multiplicity_cfg.get("seeds", DEFAULT_SEEDS))
    base_seed = (
        base_seed if base_seed is not None
        else int(multiplicity_cfg.get("base_seed", seeds[0]))
    )
    # Offset keeps the generator's RNG stream distinct from the main run's.
    set_seed(base_seed + 1000)

    paths = DefaultPaths.for_method(cf_method_name)
    target_column = cfg["specs"]["target"]
    pool_cfg = cfg.get("pool", {"runs": 15, "per_run": 5})
    robustness_cfg = cfg.get("robustness", {})

    data = load_and_prepare_data(dataset_cfg=cfg, target_column=target_column)
    training_cfg = cfg.get("training", {})
    entries = train_or_load_model_set(
        train_dataset=data["train_dataset"],
        test_dataset=data["test_dataset"],
        model_cfg=cfg,
        training_cfg=training_cfg,
        model_dir=paths.modelsPath / dataset_name,
        seeds=[base_seed],
        batch_size=training_cfg.get("batch_size", 64),
    )

    spec = CFMethodSpec(
        name=cf_method_name,
        continuous_features=data["numerical_cols"],
        categorical_features=data["categorical_cols"],
        target_column=target_column,
    )
    transformer = Transformer(spec)
    transformer.fit(data["train_dataset"].train_dataset_df)

    test_df = data["test_dataset"].test_dataset_df
    query_instances = test_df.drop(columns=[target_column]).head(n_queries)
    n_encoded = (
        len(transformer.encoded_continuous_feature_indices)
        + sum(len(g) for g in transformer.encoded_categorical_feature_indices)
    )
    train_df_for_method = _method_train_df(cfg, data, base_seed)

    draws = []
    for draw in range(2):
        query_ids, pools_by_seed = _build_model_pools(
            rashomon_entries=entries,
            cfg=cfg,
            train_df_for_method=train_df_for_method,
            target_column=target_column,
            numerical_cols=data["numerical_cols"],
            query_instances=query_instances,
            transformer=transformer,
            pool_cfg=pool_cfg,
            dataset_name=dataset_name,
            pool_base_path=paths.poolPath / "noise_control" / f"draw_{draw}",
            n_encoded=n_encoded,
        )
        draws.append(pools_by_seed[base_seed])

    geo_metric = GeometricDistanceType.from_name(
        robustness_cfg.get("geometric_metric", "l2"),
    )
    int_metric = InterventionDistanceType(
        robustness_cfg.get("intervention_metric", "jaccard_index"),
    )
    experiment = ModelMultiplicityExperiment(
        matcher=NearestCFMatcher(metric=geo_metric),
        geometric_metric=geo_metric,
        intervention_metric=int_metric,
        encoded_cont_feature_indices=transformer.encoded_continuous_feature_indices,
        encoded_cat_feature_indices=transformer.encoded_categorical_feature_indices,
    )

    results = []
    for idx, qid in enumerate(query_ids):
        x_tensor = transformer.transform(query_instances.iloc[[idx]]).squeeze(0)
        results.append(experiment.evaluate_query(
            query_uuid=qid,
            base_seed=base_seed,
            x=x_tensor,
            base_pool=draws[0][qid],
            compare_seeds=[base_seed],
            compare_pools=[draws[1][qid]],
        ))
    records = pd.DataFrame(experiment.to_records(results)).rename(columns={
        "model_instability": "noise_floor_instability",
        "model_intervention_instability": "noise_floor_intervention_instability",
    })

    out_dir = paths.multiplicityPath / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(out_dir / f"{dataset_name}_generator_noise_floor_records.csv", index=False)
    logger.info(
        "Generator noise floor %s/%s: mean instability %.4f",
        dataset_name, cf_method_name, records["noise_floor_instability"].mean(),
    )
    return {"records": records}
