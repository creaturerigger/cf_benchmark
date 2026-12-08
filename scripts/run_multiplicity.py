"""Driver for the model-multiplicity experiment across datasets and CF methods.

Mirrors ``scripts/run_parallel.py`` in spirit but sweeps the Rashomon
model set (see ``src/orchestration/multiplicity_flow.py``) instead of
input perturbations. Runs are sequential (model training/loading is the
expensive, I/O-bound part and is cached to disk per seed), with
incremental CSV output and ``--resume`` support.
"""

from __future__ import annotations

import argparse
import logging
from itertools import product
from pathlib import Path

import pandas as pd

from src.orchestration.multiplicity_flow import run_multiplicity_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = ["adult", "compas", "diabetes", "german", "heloc", "lending"]
METHODS = ["dice", "nice", "moc", "lore", "gs"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

RESULTS_CSV = Path("results/tables/model_multiplicity_run_results.csv")


def _append_row(row: dict) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    header = not RESULTS_CSV.is_file()
    pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a", header=header, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model-multiplicity experiments.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--n-queries", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    done: set[tuple[str, str]] = set()
    if args.resume and RESULTS_CSV.is_file():
        prev = pd.read_csv(RESULTS_CSV)
        done = set(zip(prev["dataset"], prev["cf_method"]))

    for dataset_name, method_name in product(args.datasets, args.methods):
        if (dataset_name, method_name) in done:
            logger.info("Skipping %s/%s (already done)", dataset_name, method_name)
            continue

        logger.info("Running model-multiplicity: %s / %s", dataset_name, method_name)
        try:
            result = run_multiplicity_pipeline(
                dataset_name=dataset_name,
                cf_method_name=method_name,
                experiment_name="model_multiplicity_experiment",
                seeds=args.seeds,
                epsilon=args.epsilon,
                n_queries=args.n_queries,
            )
        except Exception:
            logger.exception("Failed for %s/%s", dataset_name, method_name)
            continue

        pm = result["predictive_multiplicity"]
        overall = result["tables"]["overall"]
        row = {
            "dataset": dataset_name,
            "cf_method": method_name,
            "n_rashomon_models": len(result["rashomon_seeds"]),
            "rashomon_seeds": result["rashomon_seeds"],
            "ambiguity": pm["ambiguity"],
            "discrepancy": pm["discrepancy"],
            "pairwise_disagreement_rate": pm["pairwise_disagreement_rate"],
            "mean_score_variance": pm["mean_score_variance"],
        }
        if not overall.empty:
            row["mean_model_instability"] = overall["model_instability"].iloc[0]
            row["mean_model_intervention_instability"] = overall["model_intervention_instability"].iloc[0]

        _append_row(row)


if __name__ == "__main__":
    main()
