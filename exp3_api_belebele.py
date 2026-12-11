#!/usr/bin/env python3
"""Benchmark native vs non-native prompting on Belebele (multiple-choice).

This script mirrors the existing API MLQA benchmark setup but uses a
multiple-choice multilingual reading-comprehension task.

Expected dataset format per line (jsonl) is flexible; supported keys include:
- id / qid
- question
- context / passage / flores_passage
- options (list[str]) OR mc_answer1..mc_answer4
- answer_idx / gold_idx / label / correct_answer_num / answer

Answer can be index (0-based or 1-based), or letter A/B/C/D.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import unicodedata
import time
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


@dataclass
class MCQItem:
    qid: str
    question: str
    context: str
    options: List[str]
    answer_idx: int
    lang: str


@dataclass
class ModelSpec:
    provider: str
    base_url: str
    model: str
    endpoint: str
    deployment: str
    api_version: str
    api_key: str


def read_model_config(path: Path) -> Dict[str, ModelSpec]:
    obj = json.loads(path.read_text(encoding="utf-8"))

    if "azure" in obj and "models" in obj:
        azure = obj["azure"]
        provider = str(azure.get("provider", "azure_openai"))
        if provider != "azure_openai":
            raise ValueError("Shared azure config requires provider=azure_openai")

        endpoint = str(azure.get("endpoint", "")).rstrip("/")
        api_version = str(azure.get("api_version", ""))
        env_name = str(azure.get("api_key_env", ""))
        if not endpoint or not api_version or not env_name:
            raise ValueError("azure block requires endpoint, api_version, and api_key_env")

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

    out: Dict[str, ModelSpec] = {}
    for key in ("en_model", "zh_model"):
        if key not in obj:
            raise ValueError(f"Missing model config key: {key}")
        cfg = obj[key]
        provider = str(cfg.get("provider", "openai_compatible"))
        env_name = str(cfg["api_key_env"])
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
                raise ValueError(f"{key}: openai_compatible requires base_url and model")
        elif provider == "azure_openai":
            if not endpoint or not deployment or not api_version:
                raise ValueError(
                    f"{key}: azure_openai requires endpoint, deployment, api_version"
                )
        else:
            raise ValueError(
                f"{key}: unsupported provider '{provider}'. Use openai_compatible or azure_openai."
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


def _extract_options(obj: Dict[str, object]) -> List[str]:
    raw = obj.get("options")
    if isinstance(raw, list):
        opts = [str(x).strip() for x in raw if str(x).strip()]
        if len(opts) >= 4:
            return opts[:4]

    mc = []
    for k in ("mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"):
        v = obj.get(k)
        if v is None:
            continue
        txt = str(v).strip()
        if txt:
            mc.append(txt)
    if len(mc) == 4:
        return mc

    raise ValueError("Could not extract 4 options from sample")


def _to_idx(raw: object) -> int:
    if raw is None:
        raise ValueError("Missing answer label")

    txt = str(raw).strip().upper()
    if txt in {"A", "B", "C", "D"}:
        return ord(txt) - ord("A")

    if txt.isdigit():
        num = int(txt)
        if 1 <= num <= 4:
            return num - 1
        if num == 0:
            return 0

    raise ValueError(f"Unsupported answer label: {raw}")


def _extract_answer_idx(obj: Dict[str, object]) -> int:
    for key in ("answer_idx", "gold_idx", "label", "correct_answer_num", "answer"):
        if key in obj:
            return _to_idx(obj.get(key))
    raise ValueError("No answer key found")


def load_belebele(path: Path, lang: str, limit: int = 0) -> List[MCQItem]:
    out: List[MCQItem] = []

    def add_one(obj: Dict[str, object], idx: int) -> None:
        qid = str(obj.get("id") or obj.get("qid") or f"{lang}-{idx}")
        question = str(obj.get("question") or obj.get("query") or "").strip()
        context = str(obj.get("context") or obj.get("passage") or obj.get("flores_passage") or "").strip()
        options = _extract_options(obj)
        answer_idx = _extract_answer_idx(obj)
        if not question or not context:
            raise ValueError("Sample missing question/context")

        out.append(
            MCQItem(
                qid=qid,
                question=question,
                context=context,
                options=options,
                answer_idx=answer_idx,
                lang=lang,
            )
        )

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        for i, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            add_one(json.loads(line), i)
            if limit and len(out) >= limit:
                break
        return out

    parsed = json.loads(text)
    if isinstance(parsed, list):
        for i, obj in enumerate(parsed, start=1):
            add_one(obj, i)
            if limit and len(out) >= limit:
                break
        return out

    if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
        for i, obj in enumerate(parsed["data"], start=1):
            add_one(obj, i)
            if limit and len(out) >= limit:
                break
        return out

    raise ValueError(f"Unsupported dataset format: {path}")


def _options_block(options: List[str]) -> str:
    letters = ["A", "B", "C", "D"]
    return "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(options[:4]))


_ARTICLES_BY_LANG = {
    "en": re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE),
    "es": re.compile(r"\b(un|una|unos|unas|el|la|los|las)\b", flags=re.IGNORECASE),
    "de": re.compile(
        r"\b(ein|eine|einen|einem|einer|eines|der|die|das|den|dem|des)\b",
        flags=re.IGNORECASE,
    ),
    "vi": re.compile(r"\b(của|là|cái|chiếc|những)\b", flags=re.IGNORECASE),
}


def _normalize_text(text: str) -> str:
    lowered = (text or "").lower().strip()
    no_punc = "".join(ch for ch in lowered if not unicodedata.category(ch).startswith("P"))
    return " ".join(no_punc.split())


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


def _remove_articles(text: str, lang: str) -> str:
    pat = _ARTICLES_BY_LANG.get(lang)
    if not pat:
        return text
    return pat.sub(" ", text)


def normalize_answer(text: str, lang: str) -> str:
    lowered = (text or "").lower().strip()
    no_punc = "".join(ch for ch in lowered if not unicodedata.category(ch).startswith("P"))
    no_articles = _remove_articles(no_punc, lang)
    return " ".join(no_articles.split())


def tokenize_answer(text: str, lang: str) -> List[str]:
    norm = normalize_answer(text, lang)
    if not norm:
        return []
    if lang != "zh":
        return norm.split()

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


def is_exact_match(pred: str, gold: str, lang: str) -> bool:
    return normalize_answer(pred, lang) == normalize_answer(gold, lang)


def f1_score(pred: str, gold: str, lang: str) -> float:
    pt = tokenize_answer(pred, lang)
    gt = tokenize_answer(gold, lang)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0

    common = 0
    used = [False] * len(gt)
    for tok in pt:
        for i, cand in enumerate(gt):
            if not used[i] and tok == cand:
                used[i] = True
                common += 1
                break

    if common == 0:
        return 0.0

    precision = common / len(pt)
    recall = common / len(gt)
    return 2 * precision * recall / (precision + recall)


def _token_f1(a: str, b: str) -> float:
    at = _normalize_text(a).split()
    bt = _normalize_text(b).split()
    if not at and not bt:
        return 1.0
    if not at or not bt:
        return 0.0

    common = 0
    used = [False] * len(bt)
    for tok in at:
        for i, cand in enumerate(bt):
            if not used[i] and tok == cand:
                used[i] = True
                common += 1
                break

    if common == 0:
        return 0.0

    precision = common / len(at)
    recall = common / len(bt)
    return 2 * precision * recall / (precision + recall)


def make_messages(question: str, context: str, prompt_lang: str) -> List[Dict[str, str]]:
    if prompt_lang == "zh":
        system = (
            "你是问答系统。请仅根据给定上下文回答问题。"
            "只输出简短答案文本，不要解释。"
        )
        user = f"上下文:\n{context}\n\n问题:\n{question}\n\n只输出答案文本。"
    elif prompt_lang == "ar":
        system = (
            "أنت نظام أسئلة وأجوبة. أجب فقط اعتمادا على السياق المعطى. "
            "أخرج نص الإجابة فقط وبدون شرح."
        )
        user = f"السياق:\n{context}\n\nالسؤال:\n{question}\n\nأخرج نص الإجابة فقط."
    elif prompt_lang == "hi":
        system = (
            "आप एक प्रश्न-उत्तर प्रणाली हैं। केवल दिए गए संदर्भ के आधार पर उत्तर दें। "
            "केवल संक्षिप्त उत्तर-पाठ दें, कोई व्याख्या नहीं।"
        )
        user = f"संदर्भ:\n{context}\n\nप्रश्न:\n{question}\n\nकेवल उत्तर-पाठ दें।"
    else:
        system = (
            "You are a QA system. Answer only from the provided context. "
            "Return only short answer text with no explanation."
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
            print(f"  retrying in {wait}s (attempt {attempt + 1}/{_MAX_RETRIES}) ...", flush=True)
            time.sleep(wait)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        if resp.status_code not in _RETRYABLE_STATUS:
            break

    if resp.status_code == 400:
        print(f"  [skip] 400 content filter: {resp.text[:200]}", flush=True)
        return "", 0, 0

    resp.raise_for_status()
    obj = resp.json()

    msg = obj["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    usage = obj.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    return text, prompt_tokens, completion_tokens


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
            raw_em = r.get("exact_match")
            em = bool(raw_em) if isinstance(raw_em, bool) else str(raw_em).strip().lower() == "true"
            if em:
                correct += 1
            f1_sum += float(r.get("f1") or 0.0)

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
    p.add_argument("--belebele-en", type=Path, required=True)
    p.add_argument("--belebele-zh", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("results/belebele_benchmark"))
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout-s", type=int, default=60)
    p.add_argument("--sleep-ms", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--en-model-only", action="store_true", help="Skip zh_model conditions")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    load_dotenv(Path(".env"))

    en_items = load_belebele(args.belebele_en, lang="en", limit=args.limit)
    zh_items = load_belebele(args.belebele_zh, lang="zh", limit=args.limit)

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

    detail_path = args.output_dir / "belebele_native_non_native_detail.csv"
    done_keys: set = set()
    if detail_path.exists():
        import csv as _csv

        with detail_path.open(encoding="utf-8", newline="") as f:
            for row in _csv.DictReader(f):
                detail_rows.append(row)
                done_keys.add((row["condition"], row["qa_id"]))
        print(
            f"Resuming: found {len(detail_rows)} completed rows, {len(done_keys)} unique items.",
            flush=True,
        )

    total_runs = sum(len(items) for _, _, _, items in runs)
    done = len(done_keys)
    for condition, spec, prompt_lang, items in runs:
        remaining = [item for item in items if (condition, item.qid) not in done_keys]
        if not remaining:
            print(f"[{condition}] already complete, skipping.", flush=True)
            continue

        print(f"[{condition}] {len(remaining)} samples to run ...", flush=True)
        for idx, item in enumerate(remaining, start=1):
            messages = make_messages(item.question, item.context, prompt_lang)
            pred, p_tok, c_tok = call_chat_completion(
                spec=spec,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout_s,
            )
            gold_answer = item.options[item.answer_idx]
            em = is_exact_match(pred, gold_answer, item.lang)
            f1 = f1_score(pred, gold_answer, item.lang)

            row = {
                "condition": condition,
                "idx": idx,
                "qa_id": item.qid,
                "qa_lang": item.lang,
                "prompt_lang": prompt_lang,
                "question": item.question,
                "context": item.context,
                "prediction": pred,
                "gold_option_text": item.options[item.answer_idx],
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
                write_csv(detail_path, detail_rows)

            if args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)

    summary_rows = summarize(detail_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "belebele_native_non_native_detail.csv", detail_rows)
    write_csv(args.output_dir / "belebele_native_non_native_summary.csv", summary_rows)

    print(f"Wrote detail: {args.output_dir / 'belebele_native_non_native_detail.csv'}")
    print(f"Wrote summary: {args.output_dir / 'belebele_native_non_native_summary.csv'}")


if __name__ == "__main__":
    main()
