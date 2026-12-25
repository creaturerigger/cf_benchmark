#!/usr/bin/env python
"""Statistical significance tests for CF method comparison.

Implements the Demšar (2006) non-parametric framework:
  1. Rank methods per dataset per metric (rank 1 = best / lowest value)
  2. Compute average ranks across datasets
  3. Friedman test — omnibus H0: all methods perform equally
  4. Nemenyi post-hoc critical difference (CD) if Friedman rejects H0
  5. Pairwise Wilcoxon signed-rank tests with Holm correction

Additionally, for the matching strategy sensitivity analysis:
  6. TOST equivalence tests (greedy vs Hungarian)
  7. Cohen's d effect sizes

Outputs (written to results/significance/):
  ranks.csv             — per-dataset ranks and average ranks
  friedman.csv          — Friedman statistic and p-value per metric
  nemenyi_cd.csv        — critical difference and pairwise rank gaps
  pairwise_wilcoxon.csv — pairwise Wilcoxon p-values (raw + Holm-corrected)
  matching_equivalence.csv — TOST + Cohen's d for greedy vs Hungarian
  model_vs_input*.csv        — model swap vs input noise (paired by query)
  model_vs_noise_floor*.csv  — model swap vs generator noise floor
  excess_over_floor_*.csv    — method comparison on (model swap - floor)

Usage:
    python -m scripts.significance_tests
    python -m scripts.significance_tests --alpha 0.05 --epsilon 0.05
    python -m scripts.significance_tests --multiplicity-only
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 12,
})

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

METHODS  = ["dice", "nice", "moc", "lore"]
DATASETS = ["adult", "compas", "german", "heloc", "diabetes", "lending"]
METRICS  = ["proximity", "geometric_instability", "intervention_instability"]
OUT_DIR  = Path("results/significance")

# Nemenyi q_α critical values (Demšar 2006, Table 5, α=0.05)
_NEMENYI_Q = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728,
              6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_aggregated() -> pd.DataFrame:
    """Load raw records for all methods/datasets and return mean metrics per cell."""
    rows = []
    for method in METHODS:
        for dataset in DATASETS:
            p = Path("results") / method / "raw" / f"{dataset}_records.csv"
            if not p.is_file():
                logger.warning("Missing: %s", p)
                continue
            df = pd.read_csv(p)
            row = {"method": method, "dataset": dataset}
            for m in METRICS:
                row[m] = float(df[m].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _rank_methods(agg: pd.DataFrame) -> pd.DataFrame:
    """Assign ranks per dataset per metric (rank 1 = lowest = best)."""
    records = []
    for dataset in agg["dataset"].unique():
        sub = agg[agg["dataset"] == dataset].set_index("method")
        for metric in METRICS:
            vals = sub[metric].dropna()
            ranked = vals.rank(method="average", ascending=True)
            for method, rank in ranked.items():
                records.append({
                    "dataset": dataset, "method": method,
                    "metric": metric, "value": vals[method], "rank": rank,
                })
    return pd.DataFrame(records)


def _average_ranks(rank_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean rank per (method, metric) across all datasets."""
    return (
        rank_df.groupby(["method", "metric"])["rank"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "avg_rank", "std": "std_rank", "count": "n_datasets"})
        .reset_index()
    )


# ── Friedman test ─────────────────────────────────────────────────────────────

def friedman_test(rank_df: pd.DataFrame) -> pd.DataFrame:
    """Run Friedman test for each metric. Returns one row per metric."""
    rows = []
    for metric in METRICS:
        sub = rank_df[rank_df["metric"] == metric]
        pivot = sub.pivot(index="dataset", columns="method", values="rank").dropna()
        if pivot.shape[1] < 2 or pivot.shape[0] < 3:
            continue
        groups = [pivot[m].values for m in pivot.columns]
        stat, p = stats.friedmanchisquare(*groups)
        rows.append({
            "metric": metric,
            "friedman_stat": round(stat, 4),
            "p_value": round(p, 6),
            "df": len(pivot.columns) - 1,
            "n_datasets": pivot.shape[0],
            "significant": p < 0.05,
        })
        sig = "SIGNIFICANT" if p < 0.05 else "not significant"
        logger.info("Friedman | %-35s χ²=%.3f  p=%.4f  %s",
                    metric, stat, p, sig)
    return pd.DataFrame(rows)


# ── Nemenyi critical difference ───────────────────────────────────────────────

def nemenyi_cd(
    avg_ranks: pd.DataFrame,
    rank_df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute Nemenyi CD and flag which pairs exceed it."""
    rows = []
    for metric in METRICS:
        sub_r  = rank_df[rank_df["metric"] == metric]
        pivot  = sub_r.pivot(index="dataset", columns="method", values="rank").dropna()
        k      = pivot.shape[1]
        n      = pivot.shape[0]

        q = _NEMENYI_Q.get(k)
        if q is None:
            logger.warning("No q_α table entry for k=%d — skipping Nemenyi", k)
            continue
        cd = q * np.sqrt(k * (k + 1) / (6 * n))

        avg = avg_ranks[avg_ranks["metric"] == metric].set_index("method")["avg_rank"]

        for (m1, m2) in itertools.combinations(pivot.columns, 2):
            diff = abs(float(avg[m1]) - float(avg[m2]))
            rows.append({
                "metric": metric,
                "method_a": m1,
                "method_b": m2,
                "avg_rank_a": round(float(avg[m1]), 3),
                "avg_rank_b": round(float(avg[m2]), 3),
                "rank_diff": round(diff, 3),
                "cd": round(cd, 3),
                "significantly_different": diff > cd,
            })
            sig = "DIFF" if diff > cd else "same"
            logger.info("Nemenyi | %-35s %s vs %s | diff=%.3f cd=%.3f | %s",
                        metric, m1, m2, diff, cd, sig)

    return pd.DataFrame(rows)


# ── Pairwise Wilcoxon + Holm ──────────────────────────────────────────────────

def pairwise_wilcoxon(
    agg: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank tests with Holm correction per metric."""
    rows = []
    for metric in METRICS:
        pivot = (
            agg.pivot(index="dataset", columns="method", values=metric)
            .dropna()
        )
        pairs = list(itertools.combinations(pivot.columns, 2))
        raw_ps: list[float] = []
        stats_: list[float] = []

        for m1, m2 in pairs:
            d = pivot[m1].values - pivot[m2].values
            if np.all(d == 0):
                raw_ps.append(1.0)
                stats_.append(0.0)
            else:
                stat, p = stats.wilcoxon(pivot[m1].values, pivot[m2].values,
                                         alternative="two-sided")
                raw_ps.append(float(p))
                stats_.append(float(stat))

        # Holm correction
        _, holm_ps, _, _ = multipletests(raw_ps, alpha=alpha, method="holm")

        for (m1, m2), stat_v, raw_p, holm_p in zip(pairs, stats_, raw_ps, holm_ps):
            rows.append({
                "metric": metric,
                "method_a": m1, "method_b": m2,
                "wilcoxon_stat": round(stat_v, 3),
                "p_raw": round(raw_p, 6),
                "p_holm": round(float(holm_p), 6),
                "significant_holm": float(holm_p) < alpha,
            })
            sig = "SIGNIFICANT" if float(holm_p) < alpha else "not significant"
            logger.info("Wilcoxon | %-35s %s vs %s | p_raw=%.4f p_holm=%.4f | %s",
                        metric, m1, m2, raw_p, float(holm_p), sig)

    return pd.DataFrame(rows)


# ── Model multiplicity vs. input-perturbation instability ───────────────────

def model_vs_input_instability(alpha: float = 0.05) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test, per CF method, comparing:

      - ``model_instability``: how much a CF explanation changes when a
        *different but equally-accurate model* (Rashomon set) is deployed,
        from ``results/<method>/multiplicity/<dataset>/*_model_multiplicity_records.csv``.
      - ``geometric_instability``: how much a CF explanation changes under
        *small input perturbations* of the same model, from
        ``results/<method>/raw/<dataset>_records.csv`` (averaged over sigmas).

    Datasets are the paired samples (n_datasets pairs per method). Answers
    "is model multiplicity a significantly bigger (or smaller) threat to CF
    stability than input noise, for this method?"
    """
    rows = []
    for method in METHODS:
        paired = []
        for dataset in DATASETS:
            input_p = Path("results") / method / "raw" / f"{dataset}_records.csv"
            mm_p = (
                Path("results") / method / "multiplicity" / dataset
                / f"{dataset}_model_multiplicity_records.csv"
            )
            if not input_p.is_file() or not mm_p.is_file():
                continue
            input_df = pd.read_csv(input_p)
            mm_df = pd.read_csv(mm_p)
            if input_df.empty or mm_df.empty:
                continue
            paired.append({
                "dataset": dataset,
                "input_instability": float(input_df["geometric_instability"].mean()),
                "model_instability": float(mm_df["model_instability"].mean()),
            })

        if len(paired) < 3:
            logger.warning(
                "model_vs_input_instability | %-6s | only %d paired dataset(s) "
                "with both raw + multiplicity records — skipping",
                method, len(paired),
            )
            continue

        pdf = pd.DataFrame(paired)
        x = pdf["model_instability"].to_numpy()
        y = pdf["input_instability"].to_numpy()
        diff = x - y
        if np.all(diff == 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = stats.wilcoxon(x, y, alternative="two-sided")

        rows.append({
            "method": method,
            "n_datasets": len(pdf),
            "mean_model_instability": round(float(x.mean()), 4),
            "mean_input_instability": round(float(y.mean()), 4),
            "mean_diff": round(float(diff.mean()), 4),
            "wilcoxon_stat": round(float(stat), 4),
            "p_raw": round(float(p), 6),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    _, holm_ps, _, _ = multipletests(df["p_raw"], alpha=alpha, method="holm")
    df["p_holm"] = [round(float(p), 6) for p in holm_ps]
    df["significant_holm"] = df["p_holm"] < alpha
    df["dominant_source"] = np.where(
        df["mean_diff"] > 0, "model multiplicity", "input perturbation",
    )

    for _, r in df.iterrows():
        sig = "SIGNIFICANT" if r["significant_holm"] else "not significant"
        logger.info(
            "ModelVsInput | %-6s | model=%.4f input=%.4f diff=%+.4f "
            "p_raw=%.4f p_holm=%.4f | %s (%s dominates)",
            r["method"], r["mean_model_instability"], r["mean_input_instability"],
            r["mean_diff"], r["p_raw"], r["p_holm"], sig, r["dominant_source"],
        )

    return df


BASE_SEED = 42  # reference model seed used by the multiplicity runs


def _paired_cell(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank p-value and signed z-score for x - y."""
    diff = x - y
    p = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(x, y).pvalue)
    return p, float(np.sign(diff.mean()) * stats.norm.isf(p / 2.0))


def _combine_methods(cells: pd.DataFrame, value_cols: list[str], alpha: float) -> pd.DataFrame:
    """Stouffer-combine per-dataset signed z-scores per method, Holm across methods."""
    rows = []
    for method, sub in cells.groupby("method", sort=False):
        z = float(sub["z_signed"].sum() / np.sqrt(len(sub)))
        row = {"method": method, "n_datasets": len(sub)}
        row.update({c: round(float(sub[c].mean()), 4) for c in value_cols})
        row["stouffer_z"] = round(z, 4)
        row["p_raw"] = float(2.0 * stats.norm.sf(abs(z)))
        rows.append(row)
    out = pd.DataFrame(rows)
    _, holm_ps, _, _ = multipletests(out["p_raw"], alpha=alpha, method="holm")
    out["p_holm"] = holm_ps
    out["significant_holm"] = out["p_holm"] < alpha
    out["p_raw"] = out["p_raw"].round(6)
    out["p_holm"] = out["p_holm"].round(6)
    return out


def _input_to_model_query_ids(method: str, dataset: str) -> dict[str, str]:
    """Map input-noise query UUIDs to multiplicity query IDs through query features.

    Both experiments take ``test_df.head(n)``, so the rows coincide but the IDs differ.
    """
    pools = Path("results") / method / "pools"
    in_q = pools / dataset / f"{dataset}_original_queries.csv"
    mm_q = pools / "rashomon" / f"seed_{BASE_SEED}" / dataset / f"{dataset}_original_queries.csv"
    if not in_q.is_file() or not mm_q.is_file():
        return {}
    a, b = pd.read_csv(in_q), pd.read_csv(mm_q)
    cols = [c for c in a.columns if c != "query_id" and c in b.columns]

    def keys(df: pd.DataFrame) -> list[tuple]:
        return [tuple(r) for r in df[cols].round(4).to_numpy()]

    lookup: dict[tuple, str] = {}
    for k, qid in zip(keys(b), b["query_id"]):
        lookup.setdefault(k, qid)
    return {qid: lookup[k] for k, qid in zip(keys(a), a["query_id"]) if k in lookup}


def model_vs_input_paired(alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-query paired test: model-swap vs. input-noise instability.

    The 10 input-noise queries are the first 10 of the 20 multiplicity queries,
    so each query is measured under both stresses. Per (method, dataset):
    Wilcoxon signed-rank on query means (CFs and sigmas averaged). Datasets are
    combined per method with Stouffer's method, then Holm across methods.
    """
    cells = []
    for method in METHODS:
        for dataset in DATASETS:
            input_p = Path("results") / method / "raw" / f"{dataset}_records.csv"
            mm_p = (Path("results") / method / "multiplicity" / dataset
                    / f"{dataset}_model_multiplicity_records.csv")
            if not input_p.is_file() or not mm_p.is_file():
                continue
            id_map = _input_to_model_query_ids(method, dataset)
            inp = pd.read_csv(input_p).groupby("query_uuid")["geometric_instability"].mean()
            mod = pd.read_csv(mm_p).groupby("query_uuid")["model_instability"].mean()
            pairs = [(mod[id_map[q]], v) for q, v in inp.items() if id_map.get(q) in mod.index]
            if len(pairs) < 3:
                logger.warning("model_vs_input_paired | %s/%s | only %d matched queries — skipping",
                               method, dataset, len(pairs))
                continue
            x = np.array([m for m, _ in pairs])
            y = np.array([i for _, i in pairs])
            p, z = _paired_cell(x, y)
            cells.append({
                "method": method, "dataset": dataset, "n_queries": len(pairs),
                "mean_model_instability": round(float(x.mean()), 4),
                "mean_input_instability": round(float(y.mean()), 4),
                "model_larger_in": int((x > y).sum()),
                "p_raw": round(p, 6), "z_signed": z,
            })
    if not cells:
        return pd.DataFrame(), pd.DataFrame()
    cells_df = pd.DataFrame(cells)
    per_method = _combine_methods(
        cells_df, ["mean_model_instability", "mean_input_instability"], alpha,
    )
    per_method["dominant_source"] = np.where(
        per_method["stouffer_z"] > 0, "model multiplicity", "input perturbation",
    )
    return cells_df.drop(columns="z_signed"), per_method


def model_vs_noise_floor(alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-query paired test: model-swap instability vs. the generator noise floor.

    The floor comes from two pools of the *same* reference model
    (``scripts/run_multiplicity_control.py``). A model-swap instability that
    exceeds it is attributable to the model change, not CF-generator randomness.
    """
    cells = []
    for method in METHODS:
        for dataset in DATASETS:
            base = Path("results") / method / "multiplicity" / dataset
            mm_p = base / f"{dataset}_model_multiplicity_records.csv"
            fl_p = base / f"{dataset}_generator_noise_floor_records.csv"
            if not mm_p.is_file() or not fl_p.is_file():
                continue
            mod = pd.read_csv(mm_p).groupby("query_uuid")["model_instability"].mean()
            flo = pd.read_csv(fl_p).groupby("query_uuid")["noise_floor_instability"].mean()
            both = mod.index.intersection(flo.index)
            if len(both) < 3:
                continue
            x, y = mod[both].to_numpy(), flo[both].to_numpy()
            p, z = _paired_cell(x, y)
            cells.append({
                "method": method, "dataset": dataset, "n_queries": len(both),
                "mean_model_instability": round(float(x.mean()), 4),
                "mean_noise_floor": round(float(y.mean()), 4),
                "model_larger_in": int((x > y).sum()),
                "p_raw": round(p, 6), "z_signed": z,
            })
    if not cells:
        return pd.DataFrame(), pd.DataFrame()
    cells_df = pd.DataFrame(cells)
    per_method = _combine_methods(
        cells_df, ["mean_model_instability", "mean_noise_floor"], alpha,
    )
    per_method["floor_share"] = (
        per_method["mean_noise_floor"] / per_method["mean_model_instability"]
    ).round(3)
    return cells_df.drop(columns="z_signed"), per_method


def excess_over_floor(alpha: float = 0.05) -> dict[str, pd.DataFrame]:
    """Compare methods on model-swap instability minus the generator noise floor.

    Uses only the queries for which every method has a floor. Friedman runs per
    dataset (queries as blocks) and across datasets (dataset means as blocks),
    with Nemenyi pairs for the latter. Rank 1 = smallest excess = most stable.
    """
    cells, dataset_means, friedman_rows = [], {}, []
    for dataset in DATASETS:
        model, floor = {}, {}
        for method in METHODS:
            base = Path("results") / method / "multiplicity" / dataset
            mm_p = base / f"{dataset}_model_multiplicity_records.csv"
            fl_p = base / f"{dataset}_generator_noise_floor_records.csv"
            if mm_p.is_file() and fl_p.is_file():
                model[method] = pd.read_csv(mm_p).groupby("query_uuid")["model_instability"].mean()
                floor[method] = pd.read_csv(fl_p).groupby("query_uuid")["noise_floor_instability"].mean()
        if len(model) < len(METHODS):
            logger.warning("excess_over_floor | %s | missing methods — skipping", dataset)
            continue
        common = pd.concat([*model.values(), *floor.values()], axis=1, join="inner").index
        if len(common) < 3:
            continue
        excess = pd.DataFrame({m: model[m][common] - floor[m][common] for m in METHODS})
        for m in METHODS:
            cells.append({
                "method": m, "dataset": dataset, "n_queries": len(common),
                "mean_model_instability": float(model[m][common].mean()),
                "mean_noise_floor": float(floor[m][common].mean()),
                "mean_excess": float(excess[m].mean()),
            })
        dataset_means[dataset] = excess.mean()
        stat, p = stats.friedmanchisquare(*[excess[m] for m in METHODS])
        friedman_rows.append({"scope": dataset, "n_blocks": len(common),
                              "friedman_stat": float(stat), "p_raw": float(p)})
    if len(dataset_means) < 3:
        return {}

    friedman = pd.DataFrame(friedman_rows)
    _, friedman["p_holm"], _, _ = multipletests(friedman["p_raw"], alpha=alpha, method="holm")

    means = pd.DataFrame(dataset_means).T
    stat, p = stats.friedmanchisquare(*[means[m] for m in METHODS])
    friedman.loc[len(friedman)] = ["across_datasets", len(means), float(stat), float(p), float(p)]

    avg_rank = means.rank(axis=1).mean()
    cells_df = pd.DataFrame(cells)
    summary = cells_df.groupby("method", sort=False)[
        ["mean_model_instability", "mean_noise_floor", "mean_excess"]
    ].mean()
    summary["avg_rank"] = avg_rank
    summary = summary.sort_values("avg_rank").reset_index()

    k = len(METHODS)
    cd = _NEMENYI_Q[k] * np.sqrt(k * (k + 1) / (6 * len(means)))
    pairs = pd.DataFrame([
        {"method_a": a, "method_b": b, "rank_diff": abs(avg_rank[a] - avg_rank[b]),
         "cd": cd, "significantly_different": abs(avg_rank[a] - avg_rank[b]) > cd}
        for a, b in itertools.combinations(METHODS, 2)
    ])
    return {"cells": cells_df, "summary": summary, "friedman": friedman, "nemenyi": pairs}


def run_multiplicity_tests(alpha: float) -> None:
    """Run the paired multiplicity tests, save their CSVs and print summaries."""
    for name, fn in [("model_vs_input", model_vs_input_paired),
                     ("model_vs_noise_floor", model_vs_noise_floor)]:
        cells, per_method = fn(alpha=alpha)
        if per_method.empty:
            logger.warning("%s: no usable data — skipping.", name)
            continue
        cells.to_csv(OUT_DIR / f"{name}_cells.csv", index=False)
        per_method.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print("\n" + "=" * 65)
        print(name.upper().replace("_", " "))
        print("=" * 65)
        print(per_method.to_string(index=False))

    tables = excess_over_floor(alpha=alpha)
    if not tables:
        logger.warning("excess_over_floor: no usable data — skipping.")
        return
    for name, table in tables.items():
        table.to_csv(OUT_DIR / f"excess_over_floor_{name}.csv", index=False)
    print("\n" + "=" * 65)
    print("METHOD COMPARISON ON EXCESS OVER NOISE FLOOR  (rank 1 = most stable)")
    print("=" * 65)
    print(tables["summary"].round(4).to_string(index=False))
    print("\nFriedman")
    print(tables["friedman"].to_string(index=False, float_format="{:.4g}".format))
    print("\nNemenyi pairs")
    print(tables["nemenyi"].round(3).to_string(index=False))


# ── TOST + Cohen's d (matching strategy) ─────────────────────────────────────

def _tost_paired(x: np.ndarray, y: np.ndarray,
                 bound: float, alpha: float = 0.05) -> dict:
    diff = x - y
    n = len(diff)
    mean_d, std_d = diff.mean(), diff.std(ddof=1)
    se = std_d / np.sqrt(n)
    dof = n - 1

    t_crit = stats.t.ppf(1 - alpha, df=dof)
    ci_lo  = mean_d - t_crit * se
    ci_hi  = mean_d + t_crit * se

    if se == 0.0:
        return dict(mean_diff=float(mean_d), std_diff=0.0,
                    ci_90_lower=0.0, ci_90_upper=0.0,
                    t_lower=np.inf, p_lower=0.0,
                    t_upper=-np.inf, p_upper=0.0,
                    equivalent=True, dof=int(dof))

    t_lo = (mean_d + bound) / se
    t_hi = (mean_d - bound) / se
    p_lo = float(stats.t.sf(t_lo, df=dof))
    p_hi = float(stats.t.cdf(t_hi, df=dof))

    return dict(mean_diff=float(mean_d), std_diff=float(std_d),
                ci_90_lower=float(ci_lo), ci_90_upper=float(ci_hi),
                t_lower=float(t_lo), p_lower=p_lo,
                t_upper=float(t_hi), p_upper=p_hi,
                equivalent=bool(p_lo < alpha and p_hi < alpha),
                dof=int(dof))


def _cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    sd = diff.std(ddof=1)
    return 0.0 if sd == 0 else float(diff.mean() / sd)


def matching_equivalence(epsilon: float = 0.05, alpha: float = 0.05) -> pd.DataFrame:
    """TOST + Cohen's d comparing greedy vs Hungarian matcher records."""
    base = Path("results/matcher_comparison")
    rows = []
    for method in METHODS:
        for dataset in DATASETS:
            gp = base / method / "greedy"   / "raw" / f"{dataset}_records.csv"
            hp = base / method / "hungarian" / "raw" / f"{dataset}_records.csv"
            if not gp.is_file() or not hp.is_file():
                continue
            g = pd.read_csv(gp)
            h = pd.read_csv(hp)
            merged = g.merge(h, on=["query_uuid", "cf_index"], suffixes=("_g", "_h"))
            if merged.empty:
                continue
            for metric in ["geometric_instability", "intervention_instability"]:
                x = merged[f"{metric}_g"].to_numpy()
                y = merged[f"{metric}_h"].to_numpy()
                t = _tost_paired(x, y, bound=epsilon, alpha=alpha)
                d = _cohens_d_paired(x, y)
                abs_d = abs(d)
                label = ("negligible" if abs_d < 0.2 else
                         "small"      if abs_d < 0.5 else
                         "medium"     if abs_d < 0.8 else "large")
                rows.append({
                    "method": method, "dataset": dataset, "metric": metric,
                    "n_pairs": len(merged),
                    "mean_greedy": float(x.mean()), "mean_hungarian": float(y.mean()),
                    "mean_diff": t["mean_diff"], "std_diff": t["std_diff"],
                    "ci_90_lower": t["ci_90_lower"], "ci_90_upper": t["ci_90_upper"],
                    "p_lower": t["p_lower"], "p_upper": t["p_upper"],
                    "tost_equivalent": t["equivalent"],
                    "epsilon": epsilon, "alpha": alpha,
                    "cohens_d": round(d, 4), "effect_size": label,
                })
    return pd.DataFrame(rows)


# ── CD diagram ────────────────────────────────────────────────────────────────

def _cliques(sorted_names: list[str], sorted_ranks: list[float], cd: float) -> list[list[str]]:
    """Return maximal groups of methods whose rank span is < CD (not sig. different).

    A group is maximal if it cannot be extended (no additional method falls
    within CD of the group's leftmost member). Sub-groups already covered
    by a larger group are suppressed.
    """
    n = len(sorted_ranks)
    groups: list[list[str]] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and (sorted_ranks[j] - sorted_ranks[i]) < cd:
            j += 1
        if j - i > 1:
            groups.append(sorted_names[i:j])
        i += 1

    # Remove non-maximal groups (strict subsets of any other group)
    maximal: list[list[str]] = []
    for g in groups:
        g_set = set(g)
        if not any(g_set < set(other) for other in groups if other is not g):
            maximal.append(g)
    return maximal


def plot_cd_diagram(
    avg_ranks: pd.DataFrame,
    cd: float,
    metric: str,
    alpha: float,
    out_dir: Path,
) -> Path:
    """Draw a Demšar (2006) Critical Difference diagram and save to disk.

    Layout (canonical Demšar style):
      - Rank axis runs horizontally at the top (rank 1 = best = LEFT)
      - Better-ranked methods listed vertically on the LEFT with horizontal
        lines connecting to their rank tick on the axis
      - Worse-ranked methods listed on the RIGHT similarly
      - Thick black bars BELOW the axis connect methods in the same clique
        (rank span < CD, i.e. NOT significantly different)
      - CD bracket shown in the top-left corner
    """
    sub = (
        avg_ranks[avg_ranks["metric"] == metric]
        .sort_values("avg_rank")
        .reset_index(drop=True)
    )
    names  = sub["method"].tolist()
    ranks  = sub["avg_rank"].tolist()
    k      = len(names)

    # ── Convert rank → normalised x in [0, 1] ───────────────────────
    def rx(r: float) -> float:
        return (r - 1.0) / max(k - 1, 1)

    # ── Figure ───────────────────────────────────────────────────────
    half    = (k + 1) // 2          # number of methods on the left
    n_left  = half
    n_right = k - half
    row_h   = 0.13                  # vertical spacing between label rows
    fig_h   = max(3.0, 0.9 + max(n_left, n_right) * row_h * 12)

    fig, ax = plt.subplots(figsize=(7, fig_h))
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.30, 1.05)
    ax.axis("off")

    axis_y    = 0.78                # y of rank axis
    label_gap = row_h               # vertical spacing per label slot

    # ── Rank axis ────────────────────────────────────────────────────
    ax.hlines(axis_y, 0.0, 1.0, colors="black", linewidths=1.8, zorder=2)

    # Tick marks + integer labels below axis
    for r in range(1, k + 1):
        x = rx(r)
        ax.vlines(x, axis_y - 0.015, axis_y + 0.015,
                  colors="black", linewidths=1.2, zorder=3)
        ax.text(x, axis_y - 0.035, str(r),
                ha="center", va="top", fontsize=9)

    # ── CD bracket (top-left) ────────────────────────────────────────
    cd_width = cd / (k - 1)         # CD in normalised x-units
    cd_y     = axis_y + 0.18
    bh       = 0.015                # bracket half-height
    ax.hlines(cd_y, 0.0, cd_width, colors="black", linewidths=2, zorder=4)
    ax.vlines(0.0,      cd_y - bh, cd_y + bh, colors="black", linewidths=2)
    ax.vlines(cd_width, cd_y - bh, cd_y + bh, colors="black", linewidths=2)
    ax.text(cd_width / 2, cd_y + 0.03,
            f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9, style="italic")

    # ── Method labels + connecting lines ─────────────────────────────
    # Left group  (indices 0 .. half-1, better ranks):
    #   labels on the LEFT margin, horizontal line → rank position on axis
    # Right group (indices half .. k-1, worse ranks):
    #   labels on the RIGHT margin, horizontal line ← rank position

    for idx, (name, rank) in enumerate(zip(names, ranks)):
        on_left = idx < half
        slot    = idx if on_left else (k - 1 - idx)   # 0 = closest to axis
        y_label = axis_y + 0.07 + slot * label_gap

        x_rank  = rx(rank)
        ax.plot(x_rank, axis_y, "o", color="black", markersize=4.5, zorder=5)

        if on_left:
            x_label = -0.02
            ax.hlines(y_label, x_label, x_rank,
                      colors="black", linewidths=0.8, zorder=3)
            ax.vlines(x_rank, axis_y, y_label,
                      colors="black", linewidths=0.8, linestyles=":", zorder=3)
            ax.text(x_label - 0.01, y_label,
                    f"{name} ({rank:.2f})",
                    ha="right", va="center", fontsize=10, fontweight="bold")
        else:
            x_label = 1.02
            ax.hlines(y_label, x_rank, x_label,
                      colors="black", linewidths=0.8, zorder=3)
            ax.vlines(x_rank, axis_y, y_label,
                      colors="black", linewidths=0.8, linestyles=":", zorder=3)
            ax.text(x_label + 0.01, y_label,
                    f"{name} ({rank:.2f})",
                    ha="left", va="center", fontsize=10, fontweight="bold")

    # ── Clique bars below axis ────────────────────────────────────────
    clique_groups = _cliques(names, ranks, cd)
    bar_y_base    = axis_y - 0.07
    bar_gap       = 0.05
    clique_colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]  # blue, orange, green, purple

    for idx_c, group in enumerate(clique_groups):
        x_start = rx(ranks[names.index(group[0])])
        x_end   = rx(ranks[names.index(group[-1])])
        y_bar   = bar_y_base - idx_c * bar_gap
        color   = clique_colors[idx_c % len(clique_colors)]
        ax.hlines(y_bar, x_start, x_end,
                  colors=color, linewidths=7, zorder=4, alpha=0.45)

    # ── Title ────────────────────────────────────────────────────────
    metric_label = metric.replace("_", " ").title()
    ax.set_title(
        f"Critical Difference Diagram — {metric_label}  (α = {alpha})",
        fontsize=11, pad=4,
    )

    # ── Note ─────────────────────────────────────────────────────────
    ax.text(0.5, -0.22,
            "Thick bars connect methods not significantly different (rank gap < CD)",
            ha="center", va="bottom", fontsize=8, color="dimgray",
            transform=ax.transAxes)

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = metric.replace(" ", "_")
    out_path  = out_dir / f"cd_diagram_{safe_name}.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("CD diagram saved → %s", out_path)
    return out_path


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha",   type=float, default=0.05)
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="Equivalence margin for TOST (default 0.05)")
    parser.add_argument("--multiplicity-only", action="store_true",
                        help="Run only the paired model-multiplicity tests (vs. input noise, vs. noise floor)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.multiplicity_only:
        run_multiplicity_tests(args.alpha)
        print(f"\nSaved to {OUT_DIR}/")
        return

    # ── Demšar framework ──────────────────────────────────────────────
    logger.info("Loading aggregated results …")
    agg = _load_aggregated()

    logger.info("Ranking methods …")
    rank_df  = _rank_methods(agg)
    avg_r    = _average_ranks(rank_df)

    rank_df.to_csv(OUT_DIR / "ranks.csv", index=False)
    avg_r.to_csv(OUT_DIR / "average_ranks.csv", index=False)
    logger.info("Ranks saved.")

    logger.info("\n--- Friedman test ---")
    fried_df = friedman_test(rank_df)
    fried_df.to_csv(OUT_DIR / "friedman.csv", index=False)

    logger.info("\n--- Nemenyi critical difference + CD diagrams ---")
    nem_df = nemenyi_cd(avg_r, rank_df, alpha=args.alpha)
    nem_df.to_csv(OUT_DIR / "nemenyi_cd.csv", index=False)

    # One CD diagram per metric
    fig_dir = OUT_DIR / "figures"
    for metric in METRICS:
        cd_rows = nem_df[nem_df["metric"] == metric]
        if cd_rows.empty:
            continue
        cd_val = float(cd_rows["cd"].iloc[0])
        plot_cd_diagram(avg_r, cd_val, metric, args.alpha, fig_dir)

    logger.info("\n--- Pairwise Wilcoxon + Holm ---")
    wx_df = pairwise_wilcoxon(agg, alpha=args.alpha)
    wx_df.to_csv(OUT_DIR / "pairwise_wilcoxon.csv", index=False)

    # ── Model multiplicity vs. input perturbation ─────────────────────
    logger.info("\n--- Model multiplicity vs. input-perturbation instability ---")
    mvi_df = model_vs_input_instability(alpha=args.alpha)
    if not mvi_df.empty:
        mvi_df.to_csv(OUT_DIR / "model_vs_input_instability.csv", index=False)
    else:
        logger.warning("No paired model-multiplicity + raw records found — skipping.")

    run_multiplicity_tests(args.alpha)

    # ── TOST for matching strategy ────────────────────────────────────
    logger.info("\n--- TOST: matching strategy equivalence ---")
    tost_df = matching_equivalence(epsilon=args.epsilon, alpha=args.alpha)
    if not tost_df.empty:
        tost_df.to_csv(OUT_DIR / "matching_equivalence.csv", index=False)
        n_eq  = tost_df["tost_equivalent"].sum()
        n_tot = len(tost_df)
        logger.info("Matching equivalence: %d/%d (%.0f%%) within ε=%.2f",
                    n_eq, n_tot, 100 * n_eq / n_tot, args.epsilon)
    else:
        logger.warning("No matcher comparison data found — skipping TOST.")

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("AVERAGE RANKS  (rank 1 = best)")
    print("=" * 65)
    print(avg_r.pivot(index="method", columns="metric", values="avg_rank")
            .round(3).to_string())

    print("\n" + "=" * 65)
    print("FRIEDMAN TEST")
    print("=" * 65)
    print(fried_df[["metric", "friedman_stat", "p_value", "significant"]].to_string(index=False))

    print("\n" + "=" * 65)
    print("NEMENYI — significantly different pairs")
    print("=" * 65)
    sig_pairs = nem_df[nem_df["significantly_different"]]
    if sig_pairs.empty:
        print("  (none)")
    else:
        print(sig_pairs[["metric","method_a","method_b","rank_diff","cd"]].to_string(index=False))

    print("\n" + "=" * 65)
    print("PAIRWISE WILCOXON (Holm-corrected) — significant pairs")
    print("=" * 65)
    sig_wx = wx_df[wx_df["significant_holm"]]
    if sig_wx.empty:
        print("  (none)")
    else:
        print(sig_wx[["metric","method_a","method_b","p_raw","p_holm"]].to_string(index=False))

    if not mvi_df.empty:
        print("\n" + "=" * 65)
        print("MODEL MULTIPLICITY vs. INPUT PERTURBATION")
        print("=" * 65)
        print(mvi_df[["method", "n_datasets", "mean_model_instability",
                      "mean_input_instability", "p_holm", "significant_holm",
                      "dominant_source"]].to_string(index=False))

    print(f"\nAll results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
