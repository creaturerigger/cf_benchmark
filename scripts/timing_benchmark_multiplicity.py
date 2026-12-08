#!/usr/bin/env python
"""Timing benchmark for the model-multiplicity pipeline: run every working
(dataset × method) with small parameters to estimate full-scale runtime.

Mirrors scripts/timing_benchmark.py, but the "work" axis is the Rashomon-set
size K (number of models to train + build CF pools for) instead of the
sigma/M perturbation axis.

Mini params: pool=3x2=6, n_queries=2, seeds=3 (K=3 including base)
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from itertools import product

import pandas as pd

from src.orchestration.multiplicity_flow import run_multiplicity_pipeline

DATASETS = ["adult", "compas", "german", "lending", "heloc", "diabetes"]
METHODS = ["dice", "nice", "moc", "lore"]

MINI_SEEDS = [42, 43, 44]
MINI_OVERRIDES = {"pool": {"runs": 3, "per_run": 2}}
MINI_N_QUERIES = 2
MINI_EPSILON = 1.0  # keep all mini seeds in the Rashomon set regardless of accuracy

MINI_POOL_SIZE = MINI_OVERRIDES["pool"]["runs"] * MINI_OVERRIDES["pool"]["per_run"]
MINI_K = len(MINI_SEEDS)

COMBO_TIMEOUT = 600  # 10 min

# K = Rashomon-set size (including base model), pool_size = runs x per_run
SCENARIOS = {
    "Lean":      {"n_queries": 10, "pool_size": 75, "K": 10},
    "Practical": {"n_queries": 20, "pool_size": 75, "K": 10},
    "Full":      {"n_queries": 50, "pool_size": 75, "K": 20},
}


def compute_work_units(n_queries, pool_size, K):
    """CF-pool-building work: one pool_size CF pool per query, per model."""
    return n_queries * pool_size * K


MINI_WORK = compute_work_units(MINI_N_QUERIES, MINI_POOL_SIZE, MINI_K)


def extrapolate_pools(mini_seconds: float, scenario: dict) -> float:
    """Estimate pool-building + evaluation time from a mini run (scales with work)."""
    full_work = compute_work_units(**scenario)
    return mini_seconds * full_work / MINI_WORK


def extrapolate_training(mini_seconds: float, scenario: dict) -> float:
    """Estimate model-set training time (scales linearly with K, not query/pool size)."""
    return mini_seconds * scenario["K"] / MINI_K


def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s  %(message)s",
        stream=sys.stdout,
    )
    for name in ("src.cf_methods.gs_method", "growingspheres",
                 "src.cf_methods.lore_method", "lore_sa",
                 "prefect", "prefect.flow_runs", "prefect.task_runs"):
        logging.getLogger(name).setLevel(logging.CRITICAL)

    class _Timeout(Exception):
        pass

    def _alarm_handler(signum, frame):
        raise _Timeout()

    rows: list[dict] = []
    total_start = time.perf_counter()

    combos = list(product(DATASETS, METHODS))
    n_combos = len(combos)

    for i, (ds, method) in enumerate(combos, 1):
        combo = f"{ds} x {method}"
        print(f"\n[{i}/{n_combos}] {combo}", flush=True)

        t0 = time.perf_counter()
        try:
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(COMBO_TIMEOUT)
            result = run_multiplicity_pipeline(
                dataset_name=ds,
                model_name="pytorch_classifier",
                cf_method_name=method,
                experiment_name="model_multiplicity_experiment",
                seeds=MINI_SEEDS,
                epsilon=MINI_EPSILON,
                base_seed=MINI_SEEDS[0],
                n_queries=MINI_N_QUERIES,
                overrides=MINI_OVERRIDES,
            )
            signal.alarm(0)
            elapsed = time.perf_counter() - t0
            status = "OK"
            timing = {t["stage"]: t["seconds"] for t in result.get("timing", [])}
        except _Timeout:
            signal.alarm(0)
            elapsed = time.perf_counter() - t0
            status = f"TIMEOUT ({COMBO_TIMEOUT}s)"
            timing = {}
        except Exception as e:
            signal.alarm(0)
            elapsed = time.perf_counter() - t0
            status = f"FAIL: {type(e).__name__}: {e}"
            timing = {}

        train_s = timing.get("model_set_training", 0.0)
        pool_s = timing.get("model_pools", 0.0) + timing.get("model_multiplicity_evaluation", 0.0)
        fixed_s = elapsed - train_s - pool_s  # data loading, predictive multiplicity, saving

        row = {
            "dataset": ds, "method": method, "status": status,
            "mini_secs": round(elapsed, 2),
            "mini_train_secs": round(train_s, 2),
            "mini_pool_secs": round(pool_s, 2),
            "mini_fixed_secs": round(fixed_s, 2),
        }
        for name, scenario in SCENARIOS.items():
            if status == "OK":
                est = (
                    extrapolate_training(train_s, scenario)
                    + extrapolate_pools(pool_s, scenario)
                    + fixed_s
                )
            else:
                est = float("nan")
            row[f"est_{name}_hours"] = round(est / 3600, 2)

        rows.append(row)
        lean_est = row.get("est_Lean_hours", float("nan"))
        print(f"  {elapsed:.1f}s  ->  Lean est: {lean_est:.2f}h", flush=True)

    total_elapsed = time.perf_counter() - total_start

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "OK"]

    print("\n" + "=" * 80)
    print("  TIMING RESULTS")
    print("=" * 80)
    summary_cols = ["dataset", "method", "status", "mini_secs"] + [f"est_{n}_hours" for n in SCENARIOS]
    print(ok[summary_cols].to_string(index=False))

    failed = df[df["status"] != "OK"]
    if len(failed):
        print(f"\nFailed ({len(failed)}):")
        print(failed[["dataset", "method", "status"]].to_string(index=False))

    print("\n" + "=" * 80)
    print("  SCENARIO ESTIMATES (sequential total for all combos)")
    print("=" * 80)
    print(f"{'Scenario':<12} {'Params':<30} {'Total (h)':>10} {'4-core (h)':>11}")
    print("-" * 65)
    for name, scenario in SCENARIOS.items():
        col = f"est_{name}_hours"
        total_h = ok[col].sum()
        params = f"K={scenario['K']}, q={scenario['n_queries']}, pool={scenario['pool_size']}"
        print(f"{name:<12} {params:<30} {total_h:>10.1f} {total_h/4:>11.1f}")

    print(f"\nMini benchmark total: {total_elapsed/60:.1f} min")
    print(f"Working combos: {len(ok)}/{len(df)}")

    import os
    out_path = "results/tables/timing_benchmark_multiplicity.csv"
    os.makedirs("results/tables", exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
