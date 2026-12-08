import logging
import sys

from src.orchestration.multiplicity_flow import run_multiplicity_pipeline


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s  %(message)s",
        stream=sys.stdout,
    )

    result = run_multiplicity_pipeline(
        dataset_name="adult",
        model_name="pytorch_classifier",
        cf_method_name="dice",
        experiment_name="model_multiplicity_experiment",
        seeds=[42, 43, 44, 45, 46],
        epsilon=0.02,
        n_queries=3,
        overrides={"pool": {"runs": 3, "per_run": 3}},
    )

    pm = result["predictive_multiplicity"]
    print("\n── Predictive multiplicity (model-level) ──")
    print(f"  Rashomon set seeds:            {result['rashomon_seeds']}")
    print(f"  Ambiguity:                      {pm['ambiguity']:.4f}")
    print(f"  Discrepancy:                    {pm['discrepancy']:.4f}")
    print(f"  Pairwise disagreement rate:     {pm['pairwise_disagreement_rate']:.4f}")
    print(f"  Mean predicted-score variance:  {pm['mean_score_variance']:.6f}")

    print(f"\nTotal CF-multiplicity records: {len(result['records'])}")
    for key, df in result["tables"].items():
        print(f"\n── {key} ──")
        print(df.to_string())

    print("\n── Stage timing ──")
    for t in result["timing"]:
        print(f"  {t['stage']:40s} {t['seconds']:>8.3f}s")


if __name__ == "__main__":
    main()
