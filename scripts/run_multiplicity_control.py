"""Driver for the generator-noise control of the model-multiplicity experiment.

For each (dataset, CF method) it builds two pools from the same reference
model and saves their instability to
``results/<method>/multiplicity/<dataset>/<dataset>_generator_noise_floor_records.csv``.
Existing outputs are skipped with ``--resume``.
"""

from __future__ import annotations

import argparse
import logging
from itertools import product
from pathlib import Path

from src.orchestration.multiplicity_flow import run_generator_noise_control

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = ["adult", "compas", "diabetes", "german", "heloc", "lending"]
METHODS = ["dice", "nice", "moc", "lore"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generator-noise controls.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--n-queries", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    for dataset_name, method_name in product(args.datasets, args.methods):
        out = (
            Path("results") / method_name / "multiplicity" / dataset_name
            / f"{dataset_name}_generator_noise_floor_records.csv"
        )
        if args.resume and out.is_file():
            logger.info("Skipping %s/%s (already done)", dataset_name, method_name)
            continue

        logger.info("Noise control: %s / %s", dataset_name, method_name)
        try:
            run_generator_noise_control(
                dataset_name=dataset_name,
                cf_method_name=method_name,
                n_queries=args.n_queries,
            )
        except Exception:
            logger.exception("Failed for %s/%s", dataset_name, method_name)


if __name__ == "__main__":
    main()
