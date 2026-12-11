#!/usr/bin/env python3
"""LLM-as-judge evaluator for Belebele and MLQA detail CSVs.

Binary semantic-equivalence judge (0/1) using an Azure OpenAI deployment
(gpt-4.1-mini in the paper; gpt-4.1 for the second-judge audit). Results are
cached by a hash of (qa_id, prediction, gold_answer) so repeated runs skip already-judged
rows.

Usage examples
--------------
Standard OpenAI:
  python llm_judge.py \
    --detail-csv results/exp4_local_all_new/.../exp4_local_belebele_detail.csv \
    --benchmark belebele \
    --belebele-dir data/Belebele \
    --output-dir results/judge/belebele_run1 \
    --openai-api-key "$OPENAI_API_KEY"

Azure OpenAI (via model_config.json):
  python llm_judge.py \
    --detail-csv results/exp4_local_all_new/.../exp4_local_detail.csv \
    --benchmark mlqa \
    --mlqa-dir data/MLQA \
    --output-dir results/judge/mlqa_run1 \
    --model-config model_config.json \
    --judge-deployment gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# .env loader (same pattern as local benchmark scripts)
# ---------------------------------------------------------------------------

def load_dotenv(path: Path) -> None:
    """Silently load KEY=VALUE pairs from *path* into os.environ if file exists."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            os.environ[key] = val



JUDGE_SYSTEM = (
    "You are a strict QA evaluator. Your task is to judge whether a model's "
    "prediction is semantically equivalent to the gold answer, given the "
    "reading passage and question as context.\n\n"
    "Rules:\n"
    "- Output ONLY the digit 1 (correct) or 0 (incorrect). No explanation.\n"
    "- A prediction is CORRECT if it refers to the same entity, fact, or span "
    "as the gold answer, even if the wording differs slightly (paraphrase, "
    "abbreviation, partial match covering the key information).\n"
    "- A prediction is INCORRECT if it refers to a different fact, is empty, "
    "is a meta-comment, or repeats the prompt structure rather than answering."
)

JUDGE_SYSTEM_NO_CONTEXT = (
    "You are a strict QA evaluator. Your task is to judge whether a model's "
    "prediction is semantically equivalent to the gold answer.\n\n"
    "Rules:\n"
    "- Output ONLY the digit 1 (correct) or 0 (incorrect). No explanation.\n"
    "- A prediction is CORRECT if it conveys the same meaning or refers to the "
    "same entity/fact as the gold answer, even if the wording differs slightly "
    "(paraphrase, abbreviation, partial match covering the key information).\n"
    "- A prediction is INCORRECT if it refers to a different fact, is empty, "
    "is a meta-comment, or repeats the prompt structure rather than answering."
)

JUDGE_USER_TEMPLATE = (
    "Passage:\n{context}\n\n"
    "Question:\n{question}\n\n"
    "Gold answer:\n{gold}\n\n"
    "Model prediction:\n{prediction}\n\n"
    "Output only 0 or 1."
)

JUDGE_USER_TEMPLATE_NO_CONTEXT = (
    "Gold answer:\n{gold}\n\n"
    "Model prediction:\n{prediction}\n\n"
    "Output only 0 or 1."
)


# ---------------------------------------------------------------------------
# Data loaders — build id → (context, question) index from source files
# ---------------------------------------------------------------------------

def _belebele_lang_from_filename(fname: str) -> str:
    """eng_Latn.jsonl → en  (first two chars of code before underscore)."""
    stem = Path(fname).stem  # e.g. "eng_Latn"
    # Map to the short codes used by the benchmark
    _MAP = {
        "eng": "en", "zho": "zh", "arb": "ar", "hin": "hi",
        "jpn": "ja", "fra": "fr", "deu": "de", "spa": "es",
        "kor": "ko", "tur": "tr", "rus": "ru", "tha": "th",
    }
    prefix = stem.split("_")[0]
    return _MAP.get(prefix, prefix)


def build_belebele_index(belebele_dir: Path) -> Dict[str, Tuple[str, str]]:
    """Return {qa_id: (context, question)} for all Belebele JSONL files."""
    index: Dict[str, Tuple[str, str]] = {}
    for jsonl_file in sorted(belebele_dir.glob("*.jsonl")):
        lang = _belebele_lang_from_filename(jsonl_file.name)
        for idx, raw_line in enumerate(jsonl_file.read_text(encoding="utf-8").splitlines(), start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            qid = str(obj.get("id") or obj.get("qid") or f"{lang}-{idx}")
            context = str(
                obj.get("context") or obj.get("passage") or obj.get("flores_passage") or ""
            ).strip()
            question = str(obj.get("question") or obj.get("query") or "").strip()
            index[qid] = (context, question)
    return index


def build_mlqa_index(mlqa_dir: Path) -> Dict[str, Tuple[str, str]]:
    """Return {qa_id: (context, question)} for all MLQA JSON files."""
    index: Dict[str, Tuple[str, str]] = {}
    for json_file in sorted(mlqa_dir.glob("*.json")):
        obj = json.loads(json_file.read_text(encoding="utf-8"))
        for article in obj.get("data", []):
            for para in article.get("paragraphs", []):
                context = str(para.get("context", "")).strip()
                for qa in para.get("qas", []):
                    qid = str(qa.get("id", ""))
                    question = str(qa.get("question", "")).strip()
                    if qid and qid not in index:
                        index[qid] = (context, question)
    return index


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _row_hash(qa_id: str, prediction: str, gold: str) -> str:
    key = f"{qa_id}||{prediction}||{gold}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def load_cache(cache_path: Path) -> Dict[str, int]:
    if not cache_path.exists():
        return {}
    try:
        return {k: int(v) for k, v in json.loads(cache_path.read_text()).items()}
    except Exception:
        return {}


def save_cache(cache_path: Path, cache: Dict[str, int]) -> None:
    cache_path.write_text(json.dumps(cache, indent=2))


# ---------------------------------------------------------------------------
# OpenAI async judge
# ---------------------------------------------------------------------------

async def _judge_one(
    client,
    model: str,
    gold: str,
    prediction: str,
    context: str = "",
    question: str = "",
    retries: int = 3,
) -> int:
    if context and question:
        system_msg = JUDGE_SYSTEM
        user_msg = JUDGE_USER_TEMPLATE.format(
            context=context[:2000],   # guard against very long passages
            question=question[:500],
            gold=gold[:300],
            prediction=prediction[:300],
        )
    else:
        system_msg = JUDGE_SYSTEM_NO_CONTEXT
        user_msg = JUDGE_USER_TEMPLATE_NO_CONTEXT.format(
            gold=gold[:300],
            prediction=prediction[:300],
        )
    for attempt in range(retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                max_completion_tokens=3,
                timeout=20,
            )
            raw = response.choices[0].message.content.strip()
            if raw in ("0", "1"):
                return int(raw)
            raise ValueError(f"Judge returned invalid output: {raw!r}")
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [judge] failed after {retries} attempts: {exc}", file=sys.stderr)
                return -1  # mark as unresolved
            await asyncio.sleep(2 ** attempt)
    return -1


# ---------------------------------------------------------------------------
# Anthropic async judge
# ---------------------------------------------------------------------------


async def _judge_one_anthropic(
    client,
    model: str,
    gold: str,
    prediction: str,
    context: str = "",
    question: str = "",
    retries: int = 3,
) -> int:
    if context and question:
        system_msg = JUDGE_SYSTEM
        user_msg = JUDGE_USER_TEMPLATE.format(
            context=context[:2000],
            question=question[:500],
            gold=gold[:300],
            prediction=prediction[:300],
        )
    else:
        system_msg = JUDGE_SYSTEM_NO_CONTEXT
        user_msg = JUDGE_USER_TEMPLATE_NO_CONTEXT.format(
            gold=gold[:300],
            prediction=prediction[:300],
        )
    for attempt in range(retries):
        try:
            response = await client.messages.create(
                model=model,
                system=system_msg,
                messages=[{"role": "user", "content": user_msg}],
                temperature=0,
                max_tokens=1,
            )
            raw = response.content[0].text.strip()
            if raw in ("0", "1"):
                return int(raw)
            raise ValueError(f"Judge returned invalid output: {raw!r}")
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [judge/anthropic] failed after {retries} attempts: {exc}", file=sys.stderr)
                return -1
            await asyncio.sleep(2 ** attempt)
    return -1


async def run_judge(
    rows: List[Dict],
    source_index: Dict[str, Tuple[str, str]],
    cache: Dict[str, int],
    model: str,
    concurrency: int,
    api_key: str,
    azure_endpoint: Optional[str] = None,
    azure_deployment: Optional[str] = None,
    azure_api_version: str = "2024-02-01",
    use_context: bool = True,
    provider: str = "openai",
    anthropic_base_url: Optional[str] = None,
    cache_path: Optional[Path] = None,
    cache_save_interval: int = 500,
) -> List[int]:
    judge_fn = _judge_one  # default: OpenAI-compatible
    try:
        if provider == "anthropic":
            from anthropic import AsyncAnthropic
            kwargs = {"api_key": api_key}
            if anthropic_base_url:
                kwargs["base_url"] = anthropic_base_url
                # Azure AI expects 'api-key' header; also try bearer token
                # if the key looks like a JWT (starts with eyJ), use Authorization header
                if api_key.startswith("eyJ"):
                    kwargs["default_headers"] = {"Authorization": f"Bearer {api_key}"}
                else:
                    kwargs["default_headers"] = {"api-key": api_key}
            client = AsyncAnthropic(**kwargs)
            judge_fn = _judge_one_anthropic
        elif azure_endpoint:
            from openai import AsyncAzureOpenAI
            client = AsyncAzureOpenAI(
                api_key=api_key,
                azure_endpoint=azure_endpoint,
                azure_deployment=azure_deployment or model,
                api_version=azure_api_version,
            )
            # Azure uses the deployment name as the model identifier
            model = azure_deployment or model
        else:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=api_key)
    except ImportError as e:
        raise SystemExit(f"Required package not installed: {e}")
    semaphore = asyncio.Semaphore(concurrency)
    results: List[int] = [0] * len(rows)
    missing_ids: List[str] = []

    async def judge_row(i: int, row: Dict) -> None:
        qa_id = row.get("qa_id", "")
        prediction = str(row.get("prediction", "")).strip()
        gold = str(
            row.get("gold_answer") or row.get("gold_answers")
            or row.get("gold_option_text") or ""
        ).strip()

        h = _row_hash(qa_id, prediction, gold)
        if h in cache:
            results[i] = cache[h]
            return

        context, question = "", ""
        if use_context:
            lookup = source_index.get(qa_id)
            if lookup is None:
                missing_ids.append(qa_id)
                results[i] = -1
                return
            context, question = lookup

        async with semaphore:
            score = await judge_fn(
                client=client,
                model=model,
                gold=gold,
                prediction=prediction,
                context=context,
                question=question,
            )
        results[i] = score
        if score != -1:  # don't cache errors — allow retry on next run
            cache[h] = score

    # Progress reporting
    total = len(rows)
    done = 0

    async def wrap(coro, idx):
        nonlocal done
        await coro
        done += 1
        if done % 50 == 0 or done == total:
            print(f"  [{done}/{total}] judged", flush=True)
        if cache_path is not None and cache_save_interval > 0 and done % cache_save_interval == 0:
            save_cache(cache_path, cache)

    await asyncio.gather(*[wrap(judge_row(i, row), i) for i, row in enumerate(rows)])

    if missing_ids:
        unique_missing = sorted(set(missing_ids))[:10]
        print(
            f"  [warn] {len(missing_ids)} rows had no context lookup "
            f"(first 10 IDs: {unique_missing})",
            file=sys.stderr,
        )

    return results


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def compute_judge_summary(
    rows: List[Dict], judge_scores: List[int]
) -> List[Dict]:
    from collections import defaultdict

    by_cond: Dict[str, Dict] = defaultdict(lambda: {"n": 0, "correct": 0, "unresolved": 0})
    for row, score in zip(rows, judge_scores):
        cond = str(row.get("condition", "unknown"))
        by_cond[cond]["n"] += 1
        if score == 1:
            by_cond[cond]["correct"] += 1
        elif score == -1:
            by_cond[cond]["unresolved"] += 1

    out = []
    for cond, stats in sorted(by_cond.items()):
        n = stats["n"]
        correct = stats["correct"]
        unresolved = stats["unresolved"]
        judged = n - unresolved
        out.append({
            "condition": cond,
            "samples": n,
            "judged": judged,
            "unresolved": unresolved,
            "judge_correct": correct,
            "judge_accuracy": round(correct / judged, 4) if judged else "",
        })
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-as-judge for Belebele/MLQA detail CSVs")
    parser.add_argument(
        "--detail-csv", type=Path, required=True,
        help="Path to exp4_local_belebele_detail.csv or exp4_local_detail.csv",
    )
    parser.add_argument(
        "--benchmark", choices=["belebele", "mlqa"], required=True,
        help="Which benchmark the detail CSV comes from",
    )
    parser.add_argument(
        "--belebele-dir", type=Path, default=Path("data/Belebele"),
        help="Directory containing Belebele *.jsonl files",
    )
    parser.add_argument(
        "--mlqa-dir", type=Path, default=Path("data/MLQA"),
        help="Directory containing MLQA *.json files",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory for judge detail CSV, summary CSV, and cache JSON",
    )
    parser.add_argument(
        "--model-config", type=Path, default=None,
        help="Path to model_config.json with an 'azure' block (endpoint, api_version, "
             "api_key_env). When provided, uses Azure OpenAI; --openai-model selects the "
             "deployment name.",
    )
    parser.add_argument(
        "--openai-api-key", default=None,
        help="API key override. When --model-config is absent, falls back to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--openai-model", default="gpt-4o",
        help="Model name when --model-config is absent (default: gpt-4o).",
    )
    parser.add_argument(
        "--judge-deployment", default=None,
        help="Override models.judge_model.deployment for an Azure-configured run.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=8,
        help="Max parallel OpenAI requests (default: 8)",
    )
    parser.add_argument(
        "--conditions", default=None,
        help="Comma-separated list of conditions to judge (default: all)",
    )
    parser.add_argument(
        "--provider", choices=["openai", "anthropic"], default="openai",
        help="LLM provider for the judge model (default: openai)",
    )
    parser.add_argument(
        "--anthropic-model", default="claude-opus-4-7",
        help="Anthropic model name when --provider=anthropic (default: claude-opus-4-7)",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Max rows to judge per condition (default: 0 = all)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(Path(".env"))

    azure_endpoint: Optional[str] = None
    azure_api_version: str = "2024-02-01"
    azure_deployment: Optional[str] = None

    if args.provider == "anthropic":
        api_key = args.openai_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise SystemExit("Anthropic API key not provided. Set ANTHROPIC_API_KEY or use --openai-api-key.")
        judge_model = args.anthropic_model
    elif args.model_config:
        cfg = json.loads(args.model_config.read_text(encoding="utf-8"))

        # Check for a dedicated judge config block (e.g. anthropic_azure)
        judge_cfg = cfg.get("judge", {})
        if judge_cfg.get("provider") == "anthropic_azure":
            # Route judge through Anthropic SDK with Azure AI base_url
            env_name = judge_cfg.get("api_key_env", "AZURE_AI_API_KEY")
            fallback_env = judge_cfg.get("fallback_api_key_env", "")
            api_key = (
                args.openai_api_key
                or os.environ.get(env_name, "")
                or (os.environ.get(fallback_env, "") if fallback_env else "")
            )
            # If no static key, try az cli bearer token
            if not api_key:
                import subprocess
                try:
                    result = subprocess.run(
                        ["az", "account", "get-access-token",
                         "--resource", "https://cognitiveservices.azure.com",
                         "--query", "accessToken", "-o", "tsv"],
                        capture_output=True, text=True, timeout=10,
                    )
                    if result.returncode == 0 and result.stdout.strip():
                        api_key = result.stdout.strip()
                        print("  Using Azure AD bearer token from az cli")
                except Exception:
                    pass
            if not api_key:
                raise SystemExit(
                    f"No API key found. Set {env_name} or run: "
                    f"az login --scope https://cognitiveservices.azure.com/.default"
                )
            judge_model = judge_cfg.get("model", args.anthropic_model)
            # Override provider to anthropic so run_judge uses the Anthropic client
            args.provider = "anthropic"
            # Store base_url for client creation
            args._anthropic_base_url = judge_cfg.get("endpoint", "").rstrip("/")
        else:
            azure_cfg = cfg.get("azure", {})
            provider = azure_cfg.get("provider", "azure_openai")
            if provider != "azure_openai":
                raise SystemExit(f"model_config provider must be 'azure_openai', got: {provider}")
            azure_endpoint = azure_cfg.get("endpoint", "").rstrip("/")
            azure_api_version = azure_cfg.get("api_version", azure_api_version)
            env_name = azure_cfg.get("api_key_env", "AZURE_OPENAI_API_KEY")
            api_key = args.openai_api_key or os.environ.get(env_name, "")
            # Prefer models.judge_model.deployment from config; fall back to --openai-model
            judge_deployment = cfg.get("models", {}).get("judge_model", {}).get("deployment", "")
            azure_deployment = args.judge_deployment or judge_deployment or args.openai_model
            if not azure_endpoint:
                raise SystemExit("model_config azure.endpoint is required")
            if not api_key:
                raise SystemExit(f"Environment variable not set: {env_name}")
            judge_model = azure_deployment
    else:
        api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise SystemExit("API key not provided. Use --openai-api-key or set OPENAI_API_KEY.")
        judge_model = args.openai_model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "judge_cache.json"

    # Load detail CSV
    rows = list(csv.DictReader(args.detail_csv.open(encoding="utf-8")))
    print(f"Loaded {len(rows)} rows from {args.detail_csv}")

    # Filter conditions
    if args.conditions:
        keep = {c.strip() for c in args.conditions.split(",") if c.strip()}
        rows = [r for r in rows if r.get("condition") in keep]
        print(f"Filtered to {len(rows)} rows for conditions: {keep}")

    # Per-condition limit
    if args.limit > 0:
        from collections import defaultdict
        counts: Dict[str, int] = defaultdict(int)
        filtered = []
        for r in rows:
            cond = r.get("condition", "")
            if counts[cond] < args.limit:
                filtered.append(r)
                counts[cond] += 1
        rows = filtered
        print(f"Applied per-condition limit {args.limit}: {len(rows)} rows remain")

    if not rows:
        raise SystemExit("No rows to judge after filtering.")

    # Build source index
    print("Building source data index ...", flush=True)
    if args.benchmark == "belebele":
        if not args.belebele_dir.is_dir():
            raise SystemExit(f"Belebele dir not found: {args.belebele_dir}")
        source_index = build_belebele_index(args.belebele_dir)
    else:
        if not args.mlqa_dir.is_dir():
            raise SystemExit(f"MLQA dir not found: {args.mlqa_dir}")
        source_index = build_mlqa_index(args.mlqa_dir)
    print(f"  Index has {len(source_index)} entries")

    # Load cache
    cache = load_cache(cache_path)
    cached_hits = sum(
        1 for row in rows
        if _row_hash(
            row.get("qa_id", ""),
            str(row.get("prediction", "")).strip(),
            str(row.get("gold_answer") or row.get("gold_answers") or row.get("gold_option_text") or "").strip(),
        ) in cache
    )
    print(f"  Cache: {len(cache)} entries, {cached_hits}/{len(rows)} rows already cached")

    # Run judge
    print(f"Running judge ({judge_model}, provider={args.provider}, concurrency={args.concurrency}) ...", flush=True)
    t0 = time.perf_counter()
    judge_scores = asyncio.run(
        run_judge(
            rows=rows,
            source_index=source_index,
            cache=cache,
            model=judge_model,
            concurrency=args.concurrency,
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_deployment,
            azure_api_version=azure_api_version,
            use_context=True,
            provider=args.provider,
            anthropic_base_url=getattr(args, "_anthropic_base_url", None),
            cache_path=cache_path,
        )
    )
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Save cache
    save_cache(cache_path, cache)
    print(f"  Cache saved: {cache_path}")

    # Write detail CSV with judge column
    detail_out = args.output_dir / (args.detail_csv.stem + "_judged.csv")
    fieldnames = list(rows[0].keys()) + ["judge"]
    with detail_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, score in zip(rows, judge_scores):
            writer.writerow({**row, "judge": score})
    print(f"  Detail CSV: {detail_out}")

    # Write summary CSV
    summary = compute_judge_summary(rows, judge_scores)
    summary_out = args.output_dir / (args.detail_csv.stem + "_judge_summary.csv")
    with summary_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"  Summary CSV: {summary_out}")

    # Print summary table
    print("\n=== JUDGE SUMMARY ===")
    print(f"{'condition':25s} {'n':>5} {'judged':>6} {'correct':>7} {'accuracy':>9}")
    for s in summary:
        print(
            f"{s['condition']:25s} "
            f"{s['samples']:5d} "
            f"{s['judged']:6d} "
            f"{s['judge_correct']:7d} "
            f"{str(s['judge_accuracy']):>9}"
        )

    unresolved_total = sum(s["unresolved"] for s in summary)
    if unresolved_total:
        print(f"\n  Note: {unresolved_total} rows unresolved (no lookup or API failure, scored -1)")


if __name__ == "__main__":
    main()
