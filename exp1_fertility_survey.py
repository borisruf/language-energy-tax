#!/usr/bin/env python3
"""Compute per-language tokenizer statistics on parallel sentences.

The paper's overhead ratio (Omega, Table 1) is `overhead_vs_english`: mean tokens
per parallel sentence divided by the same tokenizer's English mean. It needs no
word segmentation. `fertility_tokens_per_word` is kept for reference only: it
splits on whitespace, so it is not comparable across whitespace-delimited, CJK,
and Thai scripts, and the paper does not use it.

Usage examples:
python exp1_fertility_survey.py \
    --input data/flores_plus \
    --output results/fertility_o200k.csv \
    --tiktoken o200k_base

python exp1_fertility_survey.py \
    --input data/flores_plus/eng_Latn.jsonl data/flores_plus/cmn_Hans.jsonl \
    --output results/fertility_qwen.csv \
    --hf-tokenizer Qwen/Qwen2.5-7B-Instruct

Input JSONL format (one line per sample):
{"lang":"eng_Latn","text":"Hello world."}
{"lang":"zho_Hans","text":"你好，世界。"}

FLORES+ rows are also supported directly:
{"iso_639_3":"eng","iso_15924":"Latn","text":"Hello world."}
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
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

WORD_RE = re.compile(r"\S+")


def count_words(text: str) -> int:
    # Whitespace split: a reference statistic only, not comparable across scripts.
    return len(WORD_RE.findall(text.strip()))


def chars_per_token(char_count: int, token_count: int) -> float:
    if token_count == 0:
        return 0.0
    return char_count / token_count


def _lang_from_obj(obj: Dict[str, object], source_path: Path) -> str:
    if "lang" in obj:
        return str(obj["lang"])

    if "iso_639_3" in obj and "iso_15924" in obj:
        return f"{obj['iso_639_3']}_{obj['iso_15924']}"

    # Fallback to file stem for files named like eng_Latn.jsonl.
    stem = source_path.stem
    if "_" in stem:
        return stem

    raise ValueError(
        f"Could not infer language for file {source_path}. "
        "Expected either `lang` or (`iso_639_3` and `iso_15924`)."
    )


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

            lang = _lang_from_obj(obj, path)
            rows.append({"lang": str(lang), "text": str(obj["text"])})
    return rows


def expand_input_paths(inputs: List[Path]) -> List[Path]:
    expanded: List[Path] = []
    for p in inputs:
        if p.is_dir():
            expanded.extend(sorted(p.glob("*.jsonl")))
        else:
            expanded.append(p)

    # Preserve order while removing duplicates.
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


def aggregate(rows: List[Dict[str, str]], counter) -> List[Dict[str, float]]:

    token_totals = defaultdict(int)
    word_totals = defaultdict(int)
    char_totals = defaultdict(int)
    sample_counts = defaultdict(int)
    per_sample_fertility = defaultdict(list)

    for row in rows:
        lang = row["lang"]
        text = row["text"]
        token_count = counter(text)
        word_count = count_words(text)
        char_count = len(text)

        token_totals[lang] += token_count
        word_totals[lang] += word_count
        char_totals[lang] += char_count
        sample_counts[lang] += 1

        if word_count > 0:
            per_sample_fertility[lang].append(token_count / word_count)

    out = []
    for lang in sorted(sample_counts):
        total_tokens = token_totals[lang]
        total_words = word_totals[lang]
        total_chars = char_totals[lang]
        fertility = (total_tokens / total_words) if total_words else 0.0

        out.append(
            {
                "lang": lang,
                "samples": sample_counts[lang],
                "tokens": total_tokens,
                "words": total_words,
                "chars": total_chars,
                "avg_tokens_per_sentence": (total_tokens / sample_counts[lang]),
                "fertility_tokens_per_word": fertility,
                "mean_sample_fertility": mean(per_sample_fertility[lang])
                if per_sample_fertility[lang]
                else 0.0,
                "chars_per_token": chars_per_token(total_chars, total_tokens),
            }
        )
    return out


def add_english_overhead(rows: List[Dict[str, float]], english_lang_id: str) -> None:
    """Segmentation-free overhead: tokens per parallel sentence relative to English."""
    base = None
    for row in rows:
        if row["lang"] == english_lang_id:
            base = row["avg_tokens_per_sentence"]
            break
    if base is None or base == 0:
        for row in rows:
            row["overhead_vs_english"] = 0.0
        return

    for row in rows:
        row["overhead_vs_english"] = row["avg_tokens_per_sentence"] / base


def write_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "lang",
        "samples",
        "tokens",
        "words",
        "chars",
        "avg_tokens_per_sentence",
        "fertility_tokens_per_word",
        "mean_sample_fertility",
        "chars_per_token",
        "overhead_vs_english",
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
    parser.add_argument("--tiktoken", help="tiktoken encoding name, e.g., o200k_base")
    parser.add_argument(
        "--hf-tokenizer",
        help="Hugging Face tokenizer name/path, e.g., Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument(
        "--english-lang-id",
        default="eng_Latn",
        help="Language id used as overhead baseline",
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

    if args.tiktoken:
        counter = get_tiktoken_counter(args.tiktoken)
    else:
        counter = get_hf_counter(args.hf_tokenizer)

    stats = aggregate(rows, counter)
    add_english_overhead(stats, args.english_lang_id)
    write_csv(args.output, stats)
    print(
        f"Loaded {len(rows)} samples from {len(input_files)} files. "
        f"Wrote {len(stats)} language rows to {args.output}"
    )


if __name__ == "__main__":
    main()
