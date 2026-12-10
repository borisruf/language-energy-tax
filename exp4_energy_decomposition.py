#!/usr/bin/env python3
"""Decompose per-sample GPU energy into prompt, completion, and condition effects."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def ols(features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    design = np.column_stack([np.ones(len(features)), features])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residuals = target - design @ coefficients
    r_squared = 1 - (residuals**2).sum() / ((target - target.mean()) ** 2).sum()
    return coefficients, float(r_squared)


def hc3_inference(
    features: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(features)), features])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residuals = target - design @ coefficients
    bread = np.linalg.pinv(design.T @ design)
    leverage = np.einsum("ij,jk,ik->i", design, bread, design)
    adjusted = residuals / (1 - leverage)
    meat = design.T @ (design * adjusted[:, None] ** 2)
    standard_errors = np.sqrt(np.diag(bread @ meat @ bread))
    z_scores = coefficients / standard_errors
    p_values = np.array(
        [math.erfc(abs(score) / math.sqrt(2)) for score in z_scores]
    )
    return (
        coefficients,
        coefficients - 1.96 * standard_errors,
        coefficients + 1.96 * standard_errors,
        p_values,
    )


def decompose(detail_csv: Path, excluded_models: set[str]) -> pd.DataFrame:
    data = pd.read_csv(detail_csv)
    required = {
        "model_key",
        "condition",
        "prompt_tokens",
        "completion_tokens",
        "gpu_joules",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    data = data[~data["model_key"].isin(excluded_models)].copy()
    data["nonnative"] = data["condition"].str.contains("non_native").astype(int)
    rows: list[dict[str, float | int | str]] = []

    for model_key, samples in data.groupby("model_key"):
        token_features = samples[["prompt_tokens", "completion_tokens"]].to_numpy()
        full_features = samples[
            ["prompt_tokens", "completion_tokens", "nonnative"]
        ].to_numpy()
        target = samples["gpu_joules"].to_numpy()
        token_coefficients, token_r_squared = ols(token_features, target)
        full_coefficients, full_r_squared = ols(full_features, target)
        _, ci_low, ci_high, p_values = hc3_inference(full_features, target)

        native = samples[samples["nonnative"] == 0]
        nonnative = samples[samples["nonnative"] == 1]
        native_coefficients, _ = ols(
            native[["prompt_tokens", "completion_tokens"]].to_numpy(),
            native["gpu_joules"].to_numpy(),
        )
        energy_difference = (
            nonnative["gpu_joules"].mean() - native["gpu_joules"].mean()
        )
        prompt_contribution = native_coefficients[1] * (
            nonnative["prompt_tokens"].mean() - native["prompt_tokens"].mean()
        )
        completion_contribution = native_coefficients[2] * (
            nonnative["completion_tokens"].mean()
            - native["completion_tokens"].mean()
        )
        rows.append(
            {
                "model": str(model_key),
                "samples": len(samples),
                "r2_tokens": token_r_squared,
                "delta_r2_nonnative": full_r_squared - token_r_squared,
                "joules_per_prompt_token": token_coefficients[1],
                "joules_per_completion_token": token_coefficients[2],
                "nonnative_coefficient_joules": full_coefficients[3],
                "nonnative_ci_low_hc3": ci_low[3],
                "nonnative_ci_high_hc3": ci_high[3],
                "nonnative_p_hc3": p_values[3],
                "mean_energy_difference": energy_difference,
                "prompt_contribution": prompt_contribution,
                "completion_contribution": completion_contribution,
                "residual_contribution": (
                    energy_difference
                    - prompt_contribution
                    - completion_contribution
                ),
            }
        )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("detail_csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--exclude-model",
        action="append",
        default=["airavata", "turkcell"],
        help="Model key to exclude; repeat as needed (defaults match the paper).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = decompose(args.detail_csv, set(args.exclude_model))
    print(results.round(6).to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()