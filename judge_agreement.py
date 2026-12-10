#!/usr/bin/env python3
"""Measure agreement between two binary LLM-judge result files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


KEY_COLUMNS = ["qa_id", "condition", "model_key"]
REQUIRED_COLUMNS = [*KEY_COLUMNS, "qa_lang", "judge"]


def load_judgments(path: Path, label: str, excluded_models: set[str]) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=REQUIRED_COLUMNS)
    data = data[~data["model_key"].isin(excluded_models)].copy()
    if data.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{path} contains duplicate judgment keys")
    return data.rename(columns={"judge": label})


def cohen_kappa(first: pd.Series, second: pd.Series) -> float:
    observed = (first == second).mean()
    first_positive = first.mean()
    second_positive = second.mean()
    expected = (
        first_positive * second_positive
        + (1 - first_positive) * (1 - second_positive)
    )
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def summarize(group: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "rows": len(group),
            "agreement": (group["judge_1"] == group["judge_2"]).mean(),
            "cohen_kappa": cohen_kappa(group["judge_1"], group["judge_2"]),
            "judge_1_positive_rate": group["judge_1"].mean(),
            "judge_2_positive_rate": group["judge_2"].mean(),
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judge_1_csv", type=Path)
    parser.add_argument("judge_2_csv", type=Path)
    parser.add_argument(
        "--exclude-model", action="append", default=["airavata", "turkcell"]
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    excluded_models = set(args.exclude_model)
    first = load_judgments(args.judge_1_csv, "judge_1", excluded_models)
    second = load_judgments(args.judge_2_csv, "judge_2", excluded_models)

    first_keys = first[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True)
    second_keys = second[KEY_COLUMNS].sort_values(KEY_COLUMNS).reset_index(drop=True)
    if not first_keys.equals(second_keys):
        raise ValueError("Judge files do not contain the same row keys")

    merged = first.merge(
        second.drop(columns="qa_lang"),
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    resolved = merged[
        merged["judge_1"].isin([0, 1]) & merged["judge_2"].isin([0, 1])
    ].copy()
    unresolved = len(merged) - len(resolved)
    if unresolved:
        print(f"Excluded {unresolved} rows unresolved by either judge")

    overall = summarize(resolved).to_frame().T
    overall.insert(0, "qa_lang", "all")
    by_language = pd.DataFrame(
        [
            {"qa_lang": language, **summarize(group).to_dict()}
            for language, group in resolved.groupby("qa_lang", sort=True)
        ]
    )
    result = pd.concat([overall, by_language], ignore_index=True)
    result["rows"] = result["rows"].astype(int)
    print(result.round(6).to_string(index=False))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Wrote agreement summary to {args.output}")


if __name__ == "__main__":
    main()