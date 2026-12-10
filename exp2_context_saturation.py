#!/usr/bin/env python3
"""Estimate effective context utilization across languages.

Input JSONL format:
{"doc_id":"1","lang":"eng_Latn","text":"..."}

The doc_id field is optional. If omitted, IDs are assigned from line numbers.

Usage examples:
python experiments/context_saturation.py \
    --input data/context_docs.jsonl \
  --output results/context_o200k.csv \
  --tiktoken o200k_base \
  --context-window 128000

python experiments/context_saturation.py \
    --input data/eng_Latn.jsonl data/cmn_Hans.jsonl data/wuu_Hans.jsonl \
  --output results/context_qwen.csv \
  --hf-tokenizer Qwen/Qwen2.5-7B-Instruct

python experiments/context_saturation.py \
    --input data \
    --output results/context_all_o200k.csv \
    --tiktoken o200k_base
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

try:
    import tiktoken
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: tiktoken. Install with `pip install tiktoken`."
    ) from exc

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None


def load_jsonl(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {idx}: {exc}") from exc

            if "text" not in obj:
                raise ValueError(f"Line {idx} missing required key: text")

            if "lang" in obj:
                lang = str(obj["lang"])
            elif "iso_639_3" in obj and "iso_15924" in obj:
                lang = f"{obj['iso_639_3']}_{obj['iso_15924']}"
            else:
                stem = path.stem
                if "_" in stem:
                    lang = stem
                else:
                    raise ValueError(
                        f"Could not infer language for file {path}. "
                        "Expected either `lang` or (`iso_639_3` and `iso_15924`)."
                    )

            rows.append(
                {
                    "doc_id": str(obj.get("doc_id", obj.get("id", idx))),
                    "lang": lang,
                    "text": str(obj["text"]),
                }
            )
    return rows


def expand_input_paths(inputs: List[Path]) -> List[Path]:
    expanded: List[Path] = []
    for p in inputs:
        if p.is_dir():
            expanded.extend(sorted(p.glob("*.jsonl")))
        else:
            expanded.append(p)

    seen = set()
    deduped: List[Path] = []
    for p in expanded:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        deduped.append(p)

    if not deduped:
        raise ValueError("No input JSONL files found.")
    return deduped


def get_tiktoken_counter(encoding_name: str):
    enc = tiktoken.get_encoding(encoding_name)

    def _count(text: str) -> int:
        return len(enc.encode(text))

    return _count


def get_hf_counter(model_name: str):
    if AutoTokenizer is None:
        raise SystemExit(
            "Missing dependency: transformers. Install with `pip install transformers`."
        )

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def _count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return _count


def summarize(
    rows: List[Dict[str, str]], counter, context_window: int
) -> List[Dict[str, float]]:
    totals = defaultdict(int)
    counts = defaultdict(int)

    for row in rows:
        lang = row["lang"]
        token_count = counter(row["text"])
        totals[lang] += token_count
        counts[lang] += 1

    out: List[Dict[str, float]] = []
    for lang in sorted(counts):
        avg_tokens = totals[lang] / counts[lang]
        utilization = avg_tokens / context_window if context_window > 0 else 0.0
        docs_fit = (context_window / avg_tokens) if avg_tokens > 0 else 0.0

        out.append(
            {
                "lang": lang,
                "docs": counts[lang],
                "avg_tokens_per_doc": avg_tokens,
                "context_window": context_window,
                "avg_context_utilization": utilization,
                "avg_docs_fit_in_window": docs_fit,
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "lang",
        "docs",
        "avg_tokens_per_doc",
        "context_window",
        "avg_context_utilization",
        "avg_docs_fit_in_window",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSONL files or directories containing JSONL files",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-window", type=int, default=128000)
    parser.add_argument("--tiktoken", help="tiktoken encoding name, e.g., o200k_base")
    parser.add_argument(
        "--hf-tokenizer",
        help="Hugging Face tokenizer name/path, e.g., Qwen/Qwen2.5-7B-Instruct",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.tiktoken) == bool(args.hf_tokenizer):
        raise SystemExit("Provide exactly one of --tiktoken or --hf-tokenizer.")

    input_files = expand_input_paths(args.input)
    rows: List[Dict[str, str]] = []
    for p in input_files:
        rows.extend(load_jsonl(p))

    counter = (
        get_tiktoken_counter(args.tiktoken)
        if args.tiktoken
        else get_hf_counter(args.hf_tokenizer)
    )

    out = summarize(rows, counter, args.context_window)
    write_csv(args.output, out)
    print(
        f"Loaded {len(rows)} samples from {len(input_files)} files. "
        f"Wrote {len(out)} language rows to {args.output}"
    )


if __name__ == "__main__":
    main()
