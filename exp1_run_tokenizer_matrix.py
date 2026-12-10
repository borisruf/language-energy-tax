#!/usr/bin/env python3
"""Run the full tokenizer experiment matrix with structured outputs.

This script executes the fertility and context-saturation analyses included in
this supplement.

Outputs are written to:
results/tokenizers/<tokenizer_tag>/

Example:
python exp1_run_tokenizer_matrix.py --input data/flores_plus
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def run_for_tiktoken(
    python_exec: str,
    script_dir: Path,
    output_root: Path,
    input_paths: List[Path],
    tokenizer_name: str,
    tokenizer_tag: str,
    english_lang_id: str,
    context_window: int,
) -> None:
    out_dir = output_root / tokenizer_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    fert = out_dir / f"fertility_{tokenizer_tag}.csv"
    ctx = out_dir / f"context_{tokenizer_tag}.csv"
    run_cmd(
        [
            python_exec,
            str(script_dir / "exp1_fertility_survey.py"),
            "--input",
            *[str(p) for p in input_paths],
            "--output",
            str(fert),
            "--tiktoken",
            tokenizer_name,
            "--english-lang-id",
            english_lang_id,
        ]
    )

    run_cmd(
        [
            python_exec,
            str(script_dir / "exp2_context_saturation.py"),
            "--input",
            *[str(p) for p in input_paths],
            "--output",
            str(ctx),
            "--tiktoken",
            tokenizer_name,
            "--context-window",
            str(context_window),
        ]
    )

def run_for_hf(
    python_exec: str,
    script_dir: Path,
    output_root: Path,
    input_paths: List[Path],
    hf_tokenizer: str,
    tokenizer_tag: str,
    english_lang_id: str,
    context_window: int,
) -> None:
    out_dir = output_root / tokenizer_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    fert = out_dir / f"fertility_{tokenizer_tag}.csv"
    ctx = out_dir / f"context_{tokenizer_tag}.csv"
    run_cmd(
        [
            python_exec,
            str(script_dir / "exp1_fertility_survey.py"),
            "--input",
            *[str(p) for p in input_paths],
            "--output",
            str(fert),
            "--hf-tokenizer",
            hf_tokenizer,
            "--english-lang-id",
            english_lang_id,
        ]
    )

    run_cmd(
        [
            python_exec,
            str(script_dir / "exp2_context_saturation.py"),
            "--input",
            *[str(p) for p in input_paths],
            "--output",
            str(ctx),
            "--hf-tokenizer",
            hf_tokenizer,
            "--context-window",
            str(context_window),
        ]
    )

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more files/directories consumed by experiment scripts",
    )
    p.add_argument("--english-lang-id", default="eng_Latn")
    p.add_argument("--context-window", type=int, default=128000)
    p.add_argument("--output-dir", type=Path, default=Path("results/tokenizers"))
    p.add_argument("--skip-o200k", action="store_true")
    p.add_argument("--skip-cl100k", action="store_true")
    p.add_argument("--skip-qwen25", action="store_true")
    p.add_argument("--skip-llama", action="store_true")
    p.add_argument("--skip-bloom", action="store_true")
    p.add_argument("--skip-deepseek", action="store_true")
    p.add_argument("--qwen-tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--llama-tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--bloom-tokenizer", default="bigscience/bloom-560m")
    p.add_argument("--deepseek-tokenizer", default="deepseek-ai/deepseek-llm-7b-base")
    return p.parse_args()



def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    python_exec = sys.executable

    matrix: List[Tuple[str, str]] = []
    if not args.skip_o200k:
        matrix.append(("tiktoken", "o200k"))
    if not args.skip_cl100k:
        matrix.append(("tiktoken", "cl100k"))
    if not args.skip_qwen25:
        matrix.append(("hf", "qwen25"))
    if not args.skip_llama:
        matrix.append(("hf", "llama"))
    if not args.skip_bloom:
        matrix.append(("hf", "bloom"))
    if not args.skip_deepseek:
        matrix.append(("hf", "deepseek"))

    if not matrix:
        raise SystemExit("No tokenizer runs selected.")

    for kind, tag in matrix:
        if kind == "tiktoken" and tag == "o200k":
            run_for_tiktoken(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                "o200k_base",
                "o200k",
                args.english_lang_id,
                args.context_window,
            )
        elif kind == "tiktoken" and tag == "cl100k":
            run_for_tiktoken(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                "cl100k_base",
                "cl100k",
                args.english_lang_id,
                args.context_window,
            )
        elif kind == "hf" and tag == "qwen25":
            run_for_hf(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                args.qwen_tokenizer,
                "qwen25",
                args.english_lang_id,
                args.context_window,
            )
        elif kind == "hf" and tag == "llama":
            run_for_hf(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                args.llama_tokenizer,
                "llama",
                args.english_lang_id,
                args.context_window,
            )
        elif kind == "hf" and tag == "bloom":
            run_for_hf(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                args.bloom_tokenizer,
                "bloom",
                args.english_lang_id,
                args.context_window,
            )
        elif kind == "hf" and tag == "deepseek":
            run_for_hf(
                python_exec,
                script_dir,
                args.output_dir,
                args.input,
                args.deepseek_tokenizer,
                "deepseek",
                args.english_lang_id,
                args.context_window,
            )

    print(f"Done. Outputs are under {args.output_dir}/")


if __name__ == "__main__":
    main()
