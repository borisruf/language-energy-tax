#!/usr/bin/env python3
"""Aggregate per-tokenizer experiment outputs into comparison CSVs.

Reads:
- results/tokenizers/<tag>/fertility_<tag>.csv
- results/tokenizers/<tag>/context_<tag>.csv

Writes:
- results/tokenizer_overhead_comparison.csv
- results/context_tokenizer_comparison.csv
- results/tokenizer_summary_stats.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

PREFERRED_ORDER = ["o200k", "cl100k", "qwen25", "llama", "bloom", "deepseek"]
ENGLISH_LANG = "eng_Latn"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ordered_tokenizers(found: List[str]) -> List[str]:
    found_set = set(found)
    out = [t for t in PREFERRED_ORDER if t in found_set]
    out.extend(sorted(t for t in found if t not in set(out)))
    return out


def detect_tokenizers(results_root: Path) -> List[str]:
    found: List[str] = []
    tokenizers_root = results_root / "tokenizers"
    if not tokenizers_root.exists():
        return found

    for child in tokenizers_root.iterdir():
        if not child.is_dir():
            continue
        tag = child.name
        fert = child / f"fertility_{tag}.csv"
        ctx = child / f"context_{tag}.csv"
        if fert.exists() and ctx.exists():
            found.append(tag)
    return ordered_tokenizers(found)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def aggregate(results_root: Path) -> None:
    tokenizers = detect_tokenizers(results_root)
    if not tokenizers:
        raise SystemExit("No tokenizer result folders found with fertility/context CSVs.")

    fertility_by_tok: Dict[str, Dict[str, Dict[str, str]]] = {}
    context_by_tok: Dict[str, Dict[str, Dict[str, str]]] = {}
    langs = set()

    for tok in tokenizers:
        base = results_root / "tokenizers" / tok
        fert_rows = read_csv(base / f"fertility_{tok}.csv")
        ctx_rows = read_csv(base / f"context_{tok}.csv")

        fertility_by_tok[tok] = {r["lang"]: r for r in fert_rows}
        context_by_tok[tok] = {r["lang"]: r for r in ctx_rows}

        langs |= set(fertility_by_tok[tok].keys())
        langs |= set(context_by_tok[tok].keys())

    sorted_langs = sorted(langs)

    # Overhead comparison (wide).
    overhead_fields = ["lang"]
    for tok in tokenizers:
        overhead_fields.append(f"overhead_{tok}")
    for tok in tokenizers:
        overhead_fields.append(f"fertility_{tok}")
    for tok in tokenizers:
        if tok != "cl100k":
            overhead_fields.append(f"{tok}_vs_cl100k_reduction_pct")

    overhead_rows: List[Dict[str, object]] = []
    for lang in sorted_langs:
        row: Dict[str, object] = {"lang": lang}
        cl100k_val = None
        if "cl100k" in fertility_by_tok and lang in fertility_by_tok["cl100k"]:
            cl100k_val = float(fertility_by_tok["cl100k"][lang]["overhead_vs_english"])

        for tok in tokenizers:
            fert_row = fertility_by_tok[tok].get(lang)
            if fert_row:
                row[f"overhead_{tok}"] = float(fert_row["overhead_vs_english"])
                row[f"fertility_{tok}"] = float(fert_row["fertility_tokens_per_word"])
            else:
                row[f"overhead_{tok}"] = ""
                row[f"fertility_{tok}"] = ""

        for tok in tokenizers:
            if tok == "cl100k":
                continue
            tok_key = f"overhead_{tok}"
            tok_val = row.get(tok_key)
            if isinstance(tok_val, float) and cl100k_val and cl100k_val > 0:
                row[f"{tok}_vs_cl100k_reduction_pct"] = round((1 - tok_val / cl100k_val) * 100, 2)
            else:
                row[f"{tok}_vs_cl100k_reduction_pct"] = ""

        overhead_rows.append(row)

    write_csv(results_root / "tokenizer_overhead_comparison.csv", overhead_fields, overhead_rows)

    # Context comparison (wide).
    context_fields = ["lang"]
    for tok in tokenizers:
        context_fields.append(f"avg_tokens_{tok}")
    for tok in tokenizers:
        if tok != "cl100k":
            context_fields.append(f"{tok}_vs_cl100k_token_reduction_pct")

    context_rows: List[Dict[str, object]] = []
    for lang in sorted_langs:
        row = {"lang": lang}
        cl100k_avg = None
        if "cl100k" in context_by_tok and lang in context_by_tok["cl100k"]:
            cl100k_avg = float(context_by_tok["cl100k"][lang]["avg_tokens_per_doc"])

        for tok in tokenizers:
            ctx = context_by_tok[tok].get(lang)
            row[f"avg_tokens_{tok}"] = float(ctx["avg_tokens_per_doc"]) if ctx else ""

        for tok in tokenizers:
            if tok == "cl100k":
                continue
            tok_avg = row.get(f"avg_tokens_{tok}")
            if isinstance(tok_avg, float) and cl100k_avg and cl100k_avg > 0:
                row[f"{tok}_vs_cl100k_token_reduction_pct"] = round((1 - tok_avg / cl100k_avg) * 100, 2)
            else:
                row[f"{tok}_vs_cl100k_token_reduction_pct"] = ""

        context_rows.append(row)

    write_csv(results_root / "context_tokenizer_comparison.csv", context_fields, context_rows)

    # Summary stats per tokenizer.
    summary_fields = [
        "tokenizer",
        "mean_overhead_non_english",
        "median_overhead_non_english",
        "max_overhead_lang",
        "max_overhead",
    ]
    summary_rows: List[Dict[str, object]] = []

    for tok in tokenizers:
        rows = fertility_by_tok[tok]
        vals = [
            (lang, float(r["overhead_vs_english"]))
            for lang, r in rows.items()
            if lang != ENGLISH_LANG
        ]
        if not vals:
            continue

        overheads = [v for _, v in vals]
        max_lang, max_val = max(vals, key=lambda x: x[1])

        summary_rows.append(
            {
                "tokenizer": tok,
                "mean_overhead_non_english": round(mean(overheads), 4),
                "median_overhead_non_english": round(median(overheads), 4),
                "max_overhead_lang": max_lang,
                "max_overhead": round(max_val, 4),
            }
        )

    write_csv(results_root / "tokenizer_summary_stats.csv", summary_fields, summary_rows)

    print(f"Aggregated tokenizers: {', '.join(tokenizers)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing the tokenizers/ subdirectory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    aggregate(parse_args().results_dir)
