#!/usr/bin/env python
"""Statistical equivalence tests for greedy vs Hungarian CF matching.

For each (method, dataset, metric) triple, runs:
  - TOST (Two One-Sided Tests) to test equivalence within bound ε
  - Wilcoxon signed-rank test (non-parametric paired test)
  - Cohen's d (effect size)

Null hypotheses rejected by TOST:
  H01: μ_greedy - μ_hungarian ≤ -ε   (greedy is worse by more than ε)
  H02: μ_greedy - μ_hungarian ≥ +ε   (greedy is better by more than ε)
Equivalence is declared when BOTH H01 and H02 are rejected at α=0.05,
i.e. the 90% CI of the paired difference lies entirely within [-ε, +ε].

Output: results/matcher_comparison/equivalence_tests.csv

Usage:
    python -m scripts.matcher_stats
    python -m scripts.matcher_stats --epsilon 0.05 --alpha 0.05
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

METHODS = ["dice", "nice", "moc", "lore"]
DATASETS = ["adult", "compas", "german", "heloc", "diabetes", "lending"]
METRICS = ["geometric_instability", "intervention_instability"]
BASE = Path("results/matcher_comparison")


# ── TOST implementation ────────────────────────────────────────────────────────

def tost_paired(
    x: np.ndarray,
    y: np.ndarray,
    bound: float,
    alpha: float = 0.05,
) -> dict:
    """Two One-Sided Tests for paired samples.

    Tests whether the mean paired difference (x - y) falls within [-bound, +bound].

    Parameters
    ----------
    x, y : paired observations (same length)
    bound : equivalence margin ε (must be > 0)
    alpha : significance level for each one-sided test (default 0.05,
            corresponding to a 90% CI)

    Returns
    -------
    dict with keys:
        mean_diff, std_diff, se_diff,
        ci_90_lower, ci_90_upper,
        t_lower, p_lower,   # test H01: diff ≤ -ε
        t_upper, p_upper,   # test H02: diff ≥ +ε
        equivalent,         # True if both p < alpha
        dof
    """
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n = len(diff)
    mean_d = diff.mean()
    std_d = diff.std(ddof=1)
    se = std_d / np.sqrt(n)
    dof = n - 1

    # 90% CI (two-sided α=0.10 → each tail α=0.05)
    t_crit = stats.t.ppf(1 - alpha, df=dof)
    ci_lower = mean_d - t_crit * se
    ci_upper = mean_d + t_crit * se

    if se == 0.0:
        # All differences are exactly zero — trivially equivalent.
        return {
            "mean_diff": float(mean_d), "std_diff": 0.0, "se_diff": 0.0,
            "ci_90_lower": 0.0, "ci_90_upper": 0.0,
            "t_lower": np.inf, "p_lower": 0.0,
            "t_upper": -np.inf, "p_upper": 0.0,
            "equivalent": True, "dof": int(dof),
        }

    # H01: diff ≤ -bound  →  t = (mean_d + bound) / se, one-sided upper
    t_lower = (mean_d + bound) / se
    p_lower = stats.t.sf(t_lower, df=dof)   # P(T > t_lower)

    # H02: diff ≥ +bound  →  t = (mean_d - bound) / se, one-sided lower
    t_upper = (mean_d - bound) / se
    p_upper = stats.t.cdf(t_upper, df=dof)  # P(T < t_upper)

    equivalent = bool((p_lower < alpha) and (p_upper < alpha))

    return {
        "mean_diff": float(mean_d),
        "std_diff": float(std_d),
        "se_diff": float(se),
        "ci_90_lower": float(ci_lower),
        "ci_90_upper": float(ci_upper),
        "t_lower": float(t_lower),
        "p_lower": float(p_lower),
        "t_upper": float(t_upper),
        "p_upper": float(p_upper),
        "equivalent": equivalent,
        "dof": int(dof),
    }


def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d for paired samples: mean(diff) / std(diff)."""
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    std_d = diff.std(ddof=1)
    if std_d == 0:
        return 0.0
    return float(diff.mean() / std_d)


# ── Main analysis ──────────────────────────────────────────────────────────────

def analyse_pair(
    method: str,
    dataset: str,
    metric: str,
    epsilon: float,
    alpha: float,
) -> dict | None:
    """Load paired records and run all tests for one (method, dataset, metric)."""
    greedy_path = BASE / method / "greedy" / "raw" / f"{dataset}_records.csv"
    hungarian_path = BASE / method / "hungarian" / "raw" / f"{dataset}_records.csv"

    if not greedy_path.is_file() or not hungarian_path.is_file():
        logger.debug("Missing files for %s × %s — skipping", method, dataset)
        return None

    g = pd.read_csv(greedy_path)[["query_uuid", "cf_index", metric]]
    h = pd.read_csv(hungarian_path)[["query_uuid", "cf_index", metric]]

    merged = g.merge(h, on=["query_uuid", "cf_index"], suffixes=("_g", "_h"))
    if len(merged) == 0:
        logger.warning("No paired records for %s × %s", method, dataset)
        return None

    x = merged[f"{metric}_g"].to_numpy()
    y = merged[f"{metric}_h"].to_numpy()

    # TOST
    tost = tost_paired(x, y, bound=epsilon, alpha=alpha)

    # Wilcoxon signed-rank (non-parametric paired test)
    diff = x - y
    if np.all(diff == 0):
        wilcoxon_stat, wilcoxon_p = np.nan, np.nan
    else:
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(x, y, alternative="two-sided")

    d = cohens_d_paired(x, y)

    # Effect size interpretation (Cohen 1988)
    abs_d = abs(d)
    if abs_d < 0.2:
        effect_size_label = "negligible"
    elif abs_d < 0.5:
        effect_size_label = "small"
    elif abs_d < 0.8:
        effect_size_label = "medium"
    else:
        effect_size_label = "large"

    return {
        "method": method,
        "dataset": dataset,
        "metric": metric,
        "n_pairs": len(merged),
        "mean_greedy": float(x.mean()),
        "mean_hungarian": float(y.mean()),
        "mean_diff": tost["mean_diff"],
        "std_diff": tost["std_diff"],
        "ci_90_lower": tost["ci_90_lower"],
        "ci_90_upper": tost["ci_90_upper"],
        "t_lower": tost["t_lower"],
        "p_lower": tost["p_lower"],
        "t_upper": tost["t_upper"],
        "p_upper": tost["p_upper"],
        "tost_equivalent": tost["equivalent"],
        "epsilon": epsilon,
        "alpha": alpha,
        "wilcoxon_stat": float(wilcoxon_stat) if not np.isnan(wilcoxon_stat) else None,
        "wilcoxon_p": float(wilcoxon_p) if not np.isnan(wilcoxon_p) else None,
        "cohens_d": d,
        "effect_size": effect_size_label,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TOST equivalence tests for greedy vs Hungarian matching."
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.05,
        help="Equivalence margin ε (default: 0.05).",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="Significance level for each one-sided test (default: 0.05).",
    )
    parser.add_argument(
        "--methods", nargs="+", default=METHODS,
    )
    parser.add_argument(
        "--datasets", nargs="+", default=DATASETS,
    )
    args = parser.parse_args()

    rows = []
    for method in args.methods:
        for dataset in args.datasets:
            for metric in METRICS:
                result = analyse_pair(method, dataset, metric, args.epsilon, args.alpha)
                if result is not None:
                    rows.append(result)
                    eq = "EQUIVALENT" if result["tost_equivalent"] else "not equivalent"
                    logger.info(
                        "%s × %s | %-30s | d=%.3f (%s) | p_lower=%.4f p_upper=%.4f | %s",
                        method, dataset, metric,
                        result["cohens_d"], result["effect_size"],
                        result["p_lower"], result["p_upper"],
                        eq,
                    )

    if not rows:
        logger.error("No results found. Run scripts/reeval_matcher.py first.")
        return

    df = pd.DataFrame(rows)

    out_path = BASE / "equivalence_tests.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved %d rows → %s", len(df), out_path)

    # Print summary table
    print("\n" + "=" * 70)
    print("TOST EQUIVALENCE SUMMARY  (ε=%.3f, α=%.2f)" % (args.epsilon, args.alpha))
    print("=" * 70)
    summary = df.pivot_table(
        index=["method", "metric"],
        values=["tost_equivalent", "cohens_d", "wilcoxon_p"],
        aggfunc={
            "tost_equivalent": "sum",
            "cohens_d": lambda x: round(x.abs().mean(), 4),
            "wilcoxon_p": lambda x: round(x.mean(), 4),
        },
    ).rename(columns={
        "tost_equivalent": "n_equivalent_datasets",
        "cohens_d": "mean_abs_cohens_d",
        "wilcoxon_p": "mean_wilcoxon_p",
    })
    print(summary.to_string())
    print("=" * 70)
    n_total = len(df)
    n_equiv = df["tost_equivalent"].sum()
    print(f"Equivalent: {n_equiv}/{n_total} ({100*n_equiv/n_total:.0f}%)")


if __name__ == "__main__":
    main()
