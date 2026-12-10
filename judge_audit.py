#!/usr/bin/env python3
"""Audit per-language consistency between token-overlap F1 and judge labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_rows(detail_csv: Path, excluded_models: set[str]) -> pd.DataFrame:
    data = pd.read_csv(detail_csv)
    required = {
        "f1",
        "qa_lang",
        "model_key",
        "judge",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    return data[~data["model_key"].isin(excluded_models)].copy()


def consistency_summary(data: pd.DataFrame, f1_threshold: float) -> pd.DataFrame:
    eligible = data[(data["f1"] >= f1_threshold) & data["judge"].isin([0, 1])]
    return (
        eligible.groupby("qa_lang", sort=True)["judge"]
        .agg(eligible="size", accepted="sum", acceptance_rate="mean")
        .reset_index()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("detail_csv", type=Path)
    parser.add_argument("--f1-threshold", type=float, default=0.5)
    parser.add_argument("--exclude-model", action="append", default=["airavata", "turkcell"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_rows(args.detail_csv, set(args.exclude_model))
    summary = consistency_summary(data, args.f1_threshold)
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()