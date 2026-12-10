#!/usr/bin/env python3
"""Compute percentile bootstrap confidence intervals by experiment condition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_METRICS = (
    "prompt_tokens",
    "completion_tokens",
    "gpu_joules",
    "wall_time_sec",
    "f1",
    "judge",
)


def bootstrap_mean_ci(
    values: pd.Series,
    rng: np.random.Generator,
    n_bootstrap: int,
    confidence: float,
) -> tuple[float, float, float, int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if len(numeric) == 0:
        return np.nan, np.nan, np.nan, 0

    draws = rng.choice(numeric, size=(n_bootstrap, len(numeric)), replace=True)
    means = draws.mean(axis=1)
    tail = (100 - confidence) / 2
    return (
        float(numeric.mean()),
        float(np.percentile(means, tail)),
        float(np.percentile(means, 100 - tail)),
        len(numeric),
    )


def summarize(
    detail_csv: Path,
    condition_column: str,
    metrics: list[str],
    seed: int,
    n_bootstrap: int,
    confidence: float,
) -> pd.DataFrame:
    data = pd.read_csv(detail_csv)
    if condition_column not in data.columns:
        raise ValueError(f"Missing condition column: {condition_column}")

    available_metrics = [metric for metric in metrics if metric in data.columns]
    if not available_metrics:
        raise ValueError("None of the requested metrics are present in the input CSV")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for condition, samples in data.groupby(condition_column, sort=True):
        for metric in available_metrics:
            values = samples[metric]
            if metric == "judge":
                values = values[values.isin([0, 1])]
            mean, ci_low, ci_high, sample_count = bootstrap_mean_ci(
                values, rng, n_bootstrap, confidence
            )
            rows.append(
                {
                    "condition": str(condition),
                    "metric": metric,
                    "samples": sample_count,
                    "mean": mean,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("detail_csv", type=Path)
    parser.add_argument("--condition-column", default="condition")
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--confidence", type=float, default=95.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_bootstrap < 1:
        raise SystemExit("--n-bootstrap must be positive")
    if not 0 < args.confidence < 100:
        raise SystemExit("--confidence must be between 0 and 100")

    results = summarize(
        args.detail_csv,
        args.condition_column,
        args.metrics,
        args.seed,
        args.n_bootstrap,
        args.confidence,
    )
    print(results.round(6).to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()