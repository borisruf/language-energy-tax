#!/usr/bin/env python3
"""Benchmark native vs non-native prompting on EN/ZH MLQA.

This script runs a 2x2 setup with anchored sample comparability:
1) English model on English prompts (native)
2) English model on Chinese prompts (non-native)
3) Chinese model on Chinese prompts (native)
4) Chinese model on Arabic prompts (non-native)

It reads two MLQA files (EN and ZH), queries two OpenAI-compatible chat endpoints,
and reports accuracy plus token-efficiency metrics.

Expected model config JSON (shared Azure block):
{
    "azure": {
        "provider": "azure_openai",
        "endpoint": "https://<your-resource>.openai.azure.com",
        "api_version": "2024-10-21",
        "api_key_env": "AZURE_OPENAI_API_KEY"
    },
    "models": {
        "en_model": {"deployment": "gpt-4o-mini"},
        "zh_model": {"deployment": "deepseek-v3"},
        "ar_model": {"deployment": "ALLaM-2-7b-instruct"}
    }
}

Backward-compatible legacy per-model format is also supported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


def load_dotenv(path: Path) -> None:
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


_ARTICLES_BY_LANG = {
    "en": re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE),
    "es": re.compile(r"\b(un|una|unos|unas|el|la|los|las)\b", flags=re.IGNORECASE),
    "de": re.compile(
        r"\b(ein|eine|einen|einem|einer|eines|der|die|das|den|dem|des)\b",
        flags=re.IGNORECASE,
    ),
    "vi": re.compile(r"\b(của|là|cái|chiếc|những)\b", flags=re.IGNORECASE),
}


def _is_chinese_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def _remove_punc(text: str) -> str:
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))


def _white_space_fix(text: str) -> str:
    return " ".join(text.split())


def _remove_articles(text: str, lang: str) -> str:
    pat = _ARTICLES_BY_LANG.get(lang)
    if not pat:
        return text
    return pat.sub(" ", text)


def normalize_answer(text: str, lang: str) -> str:
    t = text.lower()
    t = _remove_punc(t)
    t = _remove_articles(t, lang)
    t = _white_space_fix(t)
    return t


def tokenize_mlqa(text: str, lang: str) -> List[str]:
    norm = normalize_answer(text, lang)
    if not norm:
        return []

    if lang != "zh":
        return norm.split()

    # Approximate MLQA mixed segmentation for Chinese: char-level Chinese,
    # whitespace tokenization for non-Chinese spans.
    tokens: List[str] = []
    buf: List[str] = []

    def flush_buf() -> None:
        if not buf:
            return
        chunk = "".join(buf)
        tokens.extend(tok for tok in chunk.split() if tok)
        buf.clear()

    for ch in norm:
        if _is_chinese_char(ch):
            flush_buf()
            tokens.append(ch)
        else:
            buf.append(ch)
    flush_buf()
    return tokens


@dataclass
class QAItem:
    qid: str
    question: str
    context: str
    answers: List[str]
    lang: str


@dataclass
class ModelSpec:
    provider: str
    # openai_compatible fields
    base_url: str
    model: str
    # azure_openai fields
    endpoint: str
    deployment: str
    api_version: str
    # auth
    api_key: str


def load_mlqa(path: Path, lang: str, limit: int = 0) -> List[QAItem]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out: List[QAItem] = []

    for article in obj.get("data", []):
        for para in article.get("paragraphs", []):
            context = para.get("context", "")
            for qa in para.get("qas", []):
                ans = [a.get("text", "") for a in qa.get("answers", []) if a.get("text")]
                out.append(
                    QAItem(
                        qid=str(qa.get("id", "")),
                        question=str(qa.get("question", "")),
                        context=context,
                        answers=ans,
                        lang=lang,
                    )
                )
                if limit and len(out) >= limit:
                    return out
    return out


def read_model_config(path: Path) -> Dict[str, ModelSpec]:
    obj = json.loads(path.read_text(encoding="utf-8"))

    # New format: shared azure block + per-model deployment entries.
    if "azure" in obj and "models" in obj:
        azure = obj["azure"]
        provider = str(azure.get("provider", "azure_openai"))
        if provider != "azure_openai":
            raise ValueError("Shared azure config requires provider=azure_openai")

        endpoint = str(azure.get("endpoint", "")).rstrip("/")
        api_version = str(azure.get("api_version", ""))
        env_name = str(azure.get("api_key_env", ""))
        if not endpoint or not api_version or not env_name:
            raise ValueError(
                "azure block requires endpoint, api_version, and api_key_env"
            )

        api_key = os.environ.get(env_name, "")
        if not api_key:
            raise ValueError(f"Environment variable not set: {env_name}")

        models = obj["models"]
        out: Dict[str, ModelSpec] = {}
        for key in ("en_model", "zh_model"):
            if key not in models:
                raise ValueError(f"Missing models.{key} deployment config")
            deployment = str(models[key].get("deployment", ""))
            if not deployment:
                raise ValueError(f"models.{key} requires deployment")

            out[key] = ModelSpec(
                provider="azure_openai",
                base_url="",
                model="",
                endpoint=endpoint,
                deployment=deployment,
                api_version=api_version,
                api_key=api_key,
            )
        return out

    # Legacy format: per-model provider configs.
    out: Dict[str, ModelSpec] = {}
    for key in ("en_model", "zh_model"):
        if key not in obj:
            raise ValueError(f"Missing model config key: {key}")
        cfg = obj[key]
        provider = str(cfg.get("provider", "openai_compatible"))
        env_name = cfg["api_key_env"]
        api_key = os.environ.get(env_name, "")
        if not api_key:
            raise ValueError(f"Environment variable not set: {env_name}")

        base_url = str(cfg.get("base_url", "")).rstrip("/")
        model = str(cfg.get("model", ""))
        endpoint = str(cfg.get("endpoint", "")).rstrip("/")
        deployment = str(cfg.get("deployment", ""))
        api_version = str(cfg.get("api_version", ""))

        if provider == "openai_compatible":
            if not base_url or not model:
                raise ValueError(
                    f"{key}: openai_compatible requires base_url and model"
                )
        elif provider == "azure_openai":
            if not endpoint or not deployment or not api_version:
                raise ValueError(
                    f"{key}: azure_openai requires endpoint, deployment, api_version"
                )
        else:
            raise ValueError(
                f"{key}: unsupported provider '{provider}'. "
                "Use openai_compatible or azure_openai."
            )

        out[key] = ModelSpec(
            provider=provider,
            base_url=base_url,
            model=model,
            endpoint=endpoint,
            deployment=deployment,
            api_version=api_version,
            api_key=api_key,
        )
    return out


def make_messages(question: str, context: str, prompt_lang: str) -> List[Dict[str, str]]:
    if prompt_lang == "zh":
        system = (
            "你是一个问答系统。请只根据给定上下文回答问题。"
            "答案要尽可能短，直接输出答案文本，不要解释。"
        )
        user = f"上下文:\n{context}\n\n问题:\n{question}\n\n请只输出答案文本。"
    elif prompt_lang == "ar":
        system = (
            "أنت نظام أسئلة وأجوبة. أجب فقط اعتمادا على السياق المعطى. "
            "اجعل الإجابة قصيرة جدا وبدون شرح."
        )
        user = f"السياق:\n{context}\n\nالسؤال:\n{question}\n\nأخرج نص الإجابة فقط."
    else:
        system = (
            "You are a QA system. Answer only from the provided context. "
            "Return only a short answer span, with no explanation."
        )
        user = f"Context:\n{context}\n\nQuestion:\n{question}\n\nReturn only the answer text."

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5


def call_chat_completion(
    spec: ModelSpec,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout_s: int,
) -> Tuple[str, int, int]:
    import requests

    if spec.provider == "openai_compatible":
        url = f"{spec.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {spec.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": spec.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    elif spec.provider == "azure_openai":
        url = (
            f"{spec.endpoint}/openai/deployments/{spec.deployment}/chat/completions"
            f"?api-version={spec.api_version}"
        )
        headers = {
            "api-key": spec.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    else:
        raise ValueError(f"Unsupported provider: {spec.provider}")

    resp = None
    for attempt in range(_MAX_RETRIES):
        if attempt > 0:
            wait = 2 ** attempt
            print(f"  retrying in {wait}s (attempt {attempt + 1}/{_MAX_RETRIES}) …", flush=True)
            time.sleep(wait)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        if resp.status_code not in _RETRYABLE_STATUS:
            break

    resp.raise_for_status()
    obj = resp.json()

    msg = obj["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    usage = obj.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    return text, prompt_tokens, completion_tokens


def _safe_div(numer: float, denom: float) -> float:
    return (numer / denom) if denom else 0.0


def _f1_for_pair(pred: str, gold: str, lang: str) -> float:
    pred_toks = tokenize_mlqa(pred, lang)
    gold_toks = tokenize_mlqa(gold, lang)

    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0

    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = _safe_div(num_same, len(pred_toks))
    recall = _safe_div(num_same, len(gold_toks))
    return _safe_div(2 * precision * recall, precision + recall)


def best_f1_score(pred: str, answers: List[str], lang: str) -> float:
    vals = [_f1_for_pair(pred, a, lang) for a in answers if a]
    return max(vals) if vals else 0.0


def is_exact_match(pred: str, answers: List[str], lang: str) -> bool:
    p = normalize_answer(pred, lang)
    return any(p == normalize_answer(a, lang) for a in answers if a)


def _parse_answers(raw: object) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x)]
    if raw is None:
        return []
    txt = str(raw)
    if not txt:
        return []
    return [a.strip() for a in txt.split(" || ") if a.strip()]


def _parse_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "t", "yes", "y"}


def _infer_qa_lang(condition: str, prompt_lang: str) -> str:
    if condition.startswith("en_model_"):
        return "en"
    if condition.startswith("zh_model_"):
        return "zh"
    return prompt_lang


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_cond: Dict[str, List[Dict[str, object]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    out: List[Dict[str, object]] = []
    for cond, rs in sorted(by_cond.items()):
        n = len(rs)
        correct = 0
        f1_sum = 0.0
        for r in rs:
            condition = str(r.get("condition", ""))
            prompt_lang = str(r.get("prompt_lang", "en"))
            qa_lang = str(r.get("qa_lang") or _infer_qa_lang(condition, prompt_lang))
            pred = str(r.get("prediction", ""))
            answers = _parse_answers(r.get("gold_answers"))

            em = _parse_bool(r.get("exact_match"))
            if not em and pred and answers:
                em = is_exact_match(pred, answers, qa_lang)

            if em:
                correct += 1

            raw_f1 = r.get("f1")
            if raw_f1 is None or str(raw_f1).strip() == "":
                f1 = best_f1_score(pred, answers, qa_lang)
            else:
                f1 = float(raw_f1)
            f1_sum += f1

        p_tok = sum(int(r["prompt_tokens"]) for r in rs)
        c_tok = sum(int(r["completion_tokens"]) for r in rs)
        t_tok = p_tok + c_tok

        out.append(
            {
                "condition": cond,
                "samples": n,
                "exact_match_rate": (correct / n) if n else 0.0,
                "f1_mean": (f1_sum / n) if n else 0.0,
                "prompt_tokens_total": p_tok,
                "completion_tokens_total": c_tok,
                "total_tokens": t_tok,
                "prompt_tokens_per_sample": (p_tok / n) if n else 0.0,
                "completion_tokens_per_sample": (c_tok / n) if n else 0.0,
                "tokens_per_sample": (t_tok / n) if n else 0.0,
                "prompt_tokens_per_correct": (p_tok / correct) if correct else None,
                "completion_tokens_per_correct": (c_tok / correct) if correct else None,
                "tokens_per_correct": (t_tok / correct) if correct else None,
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mlqa-en", type=Path, required=True)
    p.add_argument("--mlqa-zh", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("results/mlqa_benchmark"))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout-s", type=int, default=60)
    p.add_argument("--sleep-ms", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--en-model-only", action="store_true", help="Skip zh_model conditions")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load local .env if present; explicit shell exports still take precedence.
    load_dotenv(Path(".env"))

    en_items = load_mlqa(args.mlqa_en, lang="en", limit=args.limit)
    zh_items = load_mlqa(args.mlqa_zh, lang="zh", limit=args.limit)

    n = min(len(en_items), len(zh_items))
    en_items = en_items[:n]
    zh_items = zh_items[:n]

    if args.dry_run:
        print(f"Dry run: loaded {len(en_items)} EN and {len(zh_items)} ZH items")
        return

    specs = read_model_config(args.model_config)
    en_spec = specs["en_model"]
    zh_spec = specs.get("zh_model")

    runs = [
        ("en_model_native_en", en_spec, "en", en_items),
        ("en_model_non_native_zh", en_spec, "zh", en_items),
    ]
    if not args.en_model_only:
        runs += [
            ("zh_model_native_zh", zh_spec, "zh", zh_items),
            ("zh_model_non_native_ar", zh_spec, "ar", zh_items),
        ]

    detail_rows: List[Dict[str, object]] = []

    # Resume: load already-completed rows from a previous interrupted run.
    detail_path = args.output_dir / "mlqa_native_non_native_detail.csv"
    done_keys: set = set()
    if detail_path.exists():
        import csv as _csv
        with detail_path.open(encoding="utf-8", newline="") as f:
            for row in _csv.DictReader(f):
                detail_rows.append(row)
                done_keys.add((row["condition"], row["qa_id"]))
        print(f"Resuming: found {len(detail_rows)} completed rows, {len(done_keys)} unique items.", flush=True)

    total_runs = sum(len(items) for _, _, _, items in runs)
    done = len(done_keys)
    for condition, spec, prompt_lang, items in runs:
        remaining = [item for item in items if (condition, item.qid) not in done_keys]
        if not remaining:
            print(f"[{condition}] already complete, skipping.", flush=True)
            continue
        print(f"[{condition}] {len(remaining)} samples to run …", flush=True)
        for idx, item in enumerate(remaining, start=1):
            messages = make_messages(item.question, item.context, prompt_lang)
            try:
                pred, p_tok, c_tok = call_chat_completion(
                    spec=spec,
                    messages=messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout_s=args.timeout_s,
                )
            except Exception as exc:
                print(f"  [skip] {condition}/{item.qid}: {exc}", flush=True)
                pred, p_tok, c_tok = "", 0, 0
            em = is_exact_match(pred, item.answers, item.lang)
            f1 = best_f1_score(pred, item.answers, item.lang)
            row = {
                "condition": condition,
                "idx": idx,
                "qa_id": item.qid,
                "qa_lang": item.lang,
                "prompt_lang": prompt_lang,
                "prediction": pred,
                "gold_answers": " || ".join(item.answers),
                "exact_match": em,
                "f1": f1,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            }
            detail_rows.append(row)
            done_keys.add((condition, item.qid))

            done += 1
            if idx % 10 == 0 or idx == len(remaining):
                print(f"  [{condition}] {idx}/{len(remaining)}  (total {done}/{total_runs})", flush=True)
                # Checkpoint: overwrite detail CSV after every 10 items.
                write_csv(detail_path, detail_rows)

            if args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)

    summary_rows = summarize(detail_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "mlqa_native_non_native_detail.csv", detail_rows)
    write_csv(args.output_dir / "mlqa_native_non_native_summary.csv", summary_rows)

    print(f"Wrote detail: {args.output_dir / 'mlqa_native_non_native_detail.csv'}")
    print(f"Wrote summary: {args.output_dir / 'mlqa_native_non_native_summary.csv'}")


if __name__ == "__main__":
    main()
