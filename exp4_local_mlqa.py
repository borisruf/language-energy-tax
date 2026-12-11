#!/usr/bin/env python3
"""Local GPU benchmark on MLQA (Experiment 4, secondary robustness run).

MLQA has no Korean, Japanese, Thai, or Russian split, so models for those
languages read English passages (anchor_lang "en" in the experiment config) and
differ only in the language of the instruction wrapper.

Runs native/non-native prompting conditions on MLQA for HF models:
- Llama (default native language: English)
- Qwen (default native language: Chinese)
- ALLaM (default native language: Arabic)
- Airavata (default native language: Hindi)

Outputs:
- detail CSV with per-sample metrics
- summary CSV with per-condition aggregates
- telemetry JSON with power traces and tagged events
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import re
import shutil
import sys
import time
import traceback
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from huggingface_hub import login as hf_login
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from energy_monitor import EnergyMonitor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from energy_monitor import EnergyMonitor


@dataclass
class QAItem:
    qid: str
    question: str
    context: str
    answers: List[str]
    lang: str


@dataclass
class ModelSpec:
    key: str
    model_id: str
    native_prompt_lang: str
    compare_langs: List[str]
    anchor_lang: str | None = None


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
    return _white_space_fix(t)


def tokenize_mlqa(text: str, lang: str) -> List[str]:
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


def _parse_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "t", "yes", "y"}


def _parse_answers(raw: object) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x)]
    if raw is None:
        return []
    txt = str(raw)
    if not txt:
        return []
    return [a.strip() for a in txt.split(" || ") if a.strip()]


def load_mlqa(path: Path, lang: str, limit: int = 0) -> List[QAItem]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out: List[QAItem] = []
    for article in obj.get("data", []):
        for para in article.get("paragraphs", []):
            context = str(para.get("context", ""))
            for qa in para.get("qas", []):
                out.append(
                    QAItem(
                        qid=str(qa.get("id", "")),
                        question=str(qa.get("question", "")),
                        context=context,
                        answers=[
                            str(a.get("text", ""))
                            for a in qa.get("answers", [])
                            if a.get("text")
                        ],
                        lang=lang,
                    )
                )
                if limit and len(out) >= limit:
                    return out
    return out


def make_messages(question: str, context: str, prompt_lang: str) -> List[Dict[str, str]]:
    if prompt_lang == "zh":
        system = (
            "你是一个问答系统。请只根据给定上下文回答问题。"
            "答案尽可能简短，不要解释。"
        )
        user = f"上下文:\n{context}\n\n问题:\n{question}\n\n只输出答案文本。"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "ar":
        system = (
            "أنت نظام أسئلة وأجوبة. أجب فقط اعتمادا على السياق المعطى. "
            "اجعل الإجابة قصيرة جدا وبدون شرح."
        )
        user = f"السياق:\n{context}\n\nالسؤال:\n{question}\n\nأخرج نص الإجابة فقط."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "ja":
        system = (
            "あなたは質問応答システムです。与えられた文脈だけを使って答えてください。"
            "説明は不要で、できるだけ短い答えのみを出力してください。"
        )
        user = f"文脈:\n{context}\n\n質問:\n{question}\n\n答えのテキストのみを出力してください。"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "ko":
        system = (
            "당신은 질의응답 시스템입니다. 주어진 문맥만 사용해 질문에 답하세요."
            "설명 없이 가능한 한 짧은 답만 출력하세요."
        )
        user = f"문맥:\n{context}\n\n질문:\n{question}\n\n정답 텍스트만 출력하세요."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "th":
        system = (
            "คุณเป็นระบบถามตอบ ให้ตอบโดยอิงจากบริบทที่ให้มาเท่านั้น"
            "และให้คำตอบสั้นที่สุดโดยไม่อธิบายเพิ่มเติม"
        )
        user = f"บริบท:\n{context}\n\nคำถาม:\n{question}\n\nให้แสดงเฉพาะข้อความคำตอบเท่านั้น"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "ru":
        system = (
            "Вы система вопросов и ответов. Отвечайте только на основе данного контекста."
            " Дайте максимально короткий ответ без пояснений."
        )
        user = f"Контекст:\n{context}\n\nВопрос:\n{question}\n\nВыведите только текст ответа."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "tr":
        system = (
            "Bir soru-cevap sistemisin. Yalnızca verilen bağlama dayanarak yanıt ver."
            " Açıklama yapma; mümkün olan en kısa cevabı ver."
        )
        user = f"Bağlam:\n{context}\n\nSoru:\n{question}\n\nYalnızca cevap metnini çıktı olarak ver."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    if prompt_lang == "hi":
        system = (
            "आप एक प्रश्न-उत्तर प्रणाली हैं। केवल दिए गए संदर्भ के आधार पर उत्तर दें।"
            "उत्तर बहुत छोटा रखें और कोई व्याख्या न दें।"
        )
        user = f"संदर्भ:\n{context}\n\nप्रश्न:\n{question}\n\nकेवल उत्तर का पाठ दें।"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    system = (
        "You are a QA system. Answer only from the provided context. "
        "Return only the short answer span with no explanation."
    )
    user = f"Context:\n{context}\n\nQuestion:\n{question}\n\nReturn only answer text."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def make_prompt(question: str, context: str, prompt_lang: str) -> str:
    # Fallback path if tokenizer has no usable chat template.
    msgs = make_messages(question, context, prompt_lang)
    return f"System:\n{msgs[0]['content']}\n\nUser:\n{msgs[1]['content']}\n\nAssistant:\n"


def load_experiment_config(path: Path) -> Tuple[Dict[str, Path], List[ModelSpec]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    datasets_raw = raw.get("datasets", {})
    models_raw = raw.get("models", [])

    if not datasets_raw:
        raise SystemExit("Experiment config has no 'datasets'.")
    if not models_raw:
        raise SystemExit("Experiment config has no 'models'.")

    datasets: Dict[str, Path] = {}
    for lang, p in datasets_raw.items():
        datasets[str(lang)] = Path(str(p))

    specs: List[ModelSpec] = []
    for m in models_raw:
        key = str(m["key"])
        model_id = str(m["model_id"])
        native = str(m["native_prompt_lang"])
        compare = [str(x) for x in m.get("compare_langs", [])]
        anchor = m.get("anchor_lang")
        anchor_lang = str(anchor) if anchor is not None else None
        if not compare:
            raise SystemExit(f"Model '{key}' in config has empty compare_langs.")
        specs.append(
            ModelSpec(
                key=key,
                model_id=model_id,
                native_prompt_lang=native,
                compare_langs=compare,
                anchor_lang=anchor_lang,
            )
        )

    return datasets, specs


def maybe_sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _build_model_inputs(
    tokenizer,
    device: str,
    messages: List[Dict[str, str]],
    prompt: str,
) -> Dict[str, torch.Tensor]:
    if getattr(tokenizer, "chat_template", None):
        try:
            chat_inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )

            if isinstance(chat_inputs, str):
                model_inputs = tokenizer(chat_inputs, return_tensors="pt", truncation=True)
                return {k: v.to(device) for k, v in model_inputs.items()}
            if hasattr(chat_inputs, "get"):
                ids = chat_inputs.get("input_ids")
                if ids is None:
                    raise ValueError("chat template output missing input_ids")
                if isinstance(ids, torch.Tensor):
                    input_ids = ids if ids.dim() == 2 else ids.unsqueeze(0)
                elif isinstance(ids, list) and ids and isinstance(ids[0], list):
                    input_ids = torch.tensor(ids, dtype=torch.long)
                elif isinstance(ids, list):
                    input_ids = torch.tensor([ids], dtype=torch.long)
                else:
                    raise TypeError("Unsupported input_ids type from chat template output")
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": torch.ones_like(input_ids, device=device),
                }
            if isinstance(chat_inputs, torch.Tensor):
                input_ids = chat_inputs if chat_inputs.dim() == 2 else chat_inputs.unsqueeze(0)
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": torch.ones_like(input_ids, device=device),
                }
            if isinstance(chat_inputs, list):
                if chat_inputs and isinstance(chat_inputs[0], list):
                    input_ids = torch.tensor(chat_inputs, dtype=torch.long)
                else:
                    input_ids = torch.tensor([chat_inputs], dtype=torch.long)
                return {
                    "input_ids": input_ids.to(device),
                    "attention_mask": torch.ones_like(input_ids, device=device),
                }
            raise TypeError(f"Unsupported chat template output type: {type(chat_inputs)}")
        except Exception:
            traceback.print_exc(limit=1)

    model_inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    return {k: v.to(device) for k, v in model_inputs.items()}


def run_single_sample(
    model,
    tokenizer,
    device: str,
    item: QAItem,
    prompt_lang: str,
    max_new_tokens: int,
    temperature: float,
    monitor: EnergyMonitor,
) -> Dict[str, object]:
    messages = make_messages(item.question, item.context, prompt_lang)
    prompt = make_prompt(item.question, item.context, prompt_lang)
    model_inputs = _build_model_inputs(
        tokenizer=tokenizer,
        device=device,
        messages=messages,
        prompt=prompt,
    )
    input_tokens = int(model_inputs["input_ids"].shape[1])

    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if hasattr(tokenizer, "additional_special_tokens"):
        for tok in tokenizer.additional_special_tokens:
            if "im_end" in tok:
                im_end_id = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(eos_ids, list):
                    if im_end_id not in eos_ids:
                        eos_ids.append(im_end_id)
                elif eos_ids != im_end_id:
                    eos_ids = [eos_ids, im_end_id]
                break

    generation_config = copy.deepcopy(model.generation_config)
    generation_config.max_length = None

    gen_kwargs = {
        "generation_config": generation_config,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": temperature if temperature > 0 else None,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if gen_kwargs["temperature"] is None:
        gen_kwargs.pop("temperature")

    maybe_sync(device)
    start_ts = time.time()
    start_perf = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**model_inputs, **gen_kwargs)
    maybe_sync(device)
    end_perf = time.perf_counter()
    end_ts = time.time()

    total_tokens = int(output_ids.shape[1])
    completion_tokens = max(total_tokens - input_tokens, 0)
    completion_ids = output_ids[0, input_tokens:]
    prediction = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
    em = is_exact_match(prediction, item.answers, item.lang)
    f1 = best_f1_score(prediction, item.answers, item.lang)

    joules = monitor.integrate_joules(start_ts=start_ts, end_ts=end_ts)

    return {
        "qa_id": item.qid,
        "prediction": prediction,
        "gold_answers": " || ".join(item.answers),
        "exact_match": em,
        "f1": f1,
        "qa_lang": item.lang,
        "prompt_tokens": input_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": input_tokens + completion_tokens,
        "wall_time_sec": end_perf - start_perf,
        "gpu_joules": joules,
    }


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_cond: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_cond.setdefault(str(row["condition"]), []).append(row)

    out: List[Dict[str, object]] = []
    for condition, cond_rows in sorted(by_cond.items()):
        n = len(cond_rows)
        correct = 0
        f1_sum = 0.0
        for r in cond_rows:
            pred = str(r.get("prediction", ""))
            answers = _parse_answers(r.get("gold_answers"))
            qa_lang = str(r.get("qa_lang") or "en")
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

        total_prompt_tokens = sum(int(r["prompt_tokens"]) for r in cond_rows)
        total_completion_tokens = sum(int(r["completion_tokens"]) for r in cond_rows)
        total_tokens = sum(int(r["total_tokens"]) for r in cond_rows)
        total_joules = sum(float(r["gpu_joules"]) for r in cond_rows)
        total_wall = sum(float(r["wall_time_sec"]) for r in cond_rows)

        out.append(
            {
                "condition": condition,
                "samples": n,
                "exact_match_rate": (correct / n) if n else 0.0,
                "f1_mean": (f1_sum / n) if n else 0.0,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "prompt_tokens_per_sample": (total_prompt_tokens / n) if n else 0.0,
                "completion_tokens_per_sample": (total_completion_tokens / n) if n else 0.0,
                "tokens_per_sample": (total_tokens / n) if n else 0.0,
                "prompt_tokens_per_correct": (total_prompt_tokens / correct) if correct else None,
                "completion_tokens_per_correct": (total_completion_tokens / correct) if correct else None,
                "tokens_per_correct": (total_tokens / correct) if correct else None,
                "total_gpu_joules": total_joules,
                "joules_per_sample": (total_joules / n) if n else 0.0,
                "joules_per_correct": (total_joules / correct) if correct else None,
                "total_wall_time_sec": total_wall,
                "wall_time_per_sample_sec": (total_wall / n) if n else 0.0,
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=Path("exp4_mlqa_matrix.example.json"),
        help="JSON config with dataset paths and model matrix",
    )
    parser.add_argument("--mlqa-en", type=Path, required=False, default=None)
    parser.add_argument("--mlqa-zh", type=Path, required=False, default=None)
    parser.add_argument("--mlqa-ar", type=Path, required=False, default=None)
    parser.add_argument("--mlqa-hi", type=Path, required=False, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sample-rate-ms", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--llama-model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--arabic-model", default="humain-ai/ALLaM-7B-Instruct-preview")
    parser.add_argument("--japanese-model", default="tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.3")
    parser.add_argument("--hindi-model", default="ai4bharat/Airavata")
    parser.add_argument(
        "--models",
        default="llama,qwen,allam,exaone,swallow,typhoon,yandex",
        help=(
            "Comma-separated model keys to run: "
            "llama,qwen,allam,airavata,swallow,exaone,typhoon,yandex,turkcell"
        ),
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--hf-token", default=None, help="Hugging Face token for gated models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.hf_token:
        hf_login(token=args.hf_token)
        print("Logged in to Hugging Face Hub.", flush=True)

    datasets_cfg, specs = load_experiment_config(args.experiment_config)

    # Legacy CLI args still accepted; only used if config doesn't define these languages.
    if args.mlqa_en:
        datasets_cfg.setdefault("en", args.mlqa_en)
    if args.mlqa_zh:
        datasets_cfg.setdefault("zh", args.mlqa_zh)
    if args.mlqa_ar:
        datasets_cfg.setdefault("ar", args.mlqa_ar)
    if args.mlqa_hi:
        datasets_cfg.setdefault("hi", args.mlqa_hi)

    requested = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    valid = {s.key for s in specs}
    unknown = requested - valid
    if unknown:
        raise SystemExit(f"Unknown model key(s) in --models: {sorted(unknown)}")
    specs = [s for s in specs if s.key in requested]
    if not specs:
        raise SystemExit("No models selected. Use --models with keys from experiment config.")

    needed_langs = set()
    for s in specs:
        anchor_lang = s.anchor_lang or s.native_prompt_lang
        needed_langs.add(anchor_lang)

    missing_langs = [lang for lang in sorted(needed_langs) if lang not in datasets_cfg]
    if missing_langs:
        raise SystemExit(f"Missing dataset paths for languages: {missing_langs}")

    items_by_lang: Dict[str, List[QAItem]] = {}
    for lang in sorted(needed_langs):
        p = datasets_cfg[lang]
        if not p.is_absolute():
            p = Path.cwd() / p
        items_by_lang[lang] = load_mlqa(p, lang=lang, limit=args.limit)

    n = min(len(items_by_lang[lang]) for lang in needed_langs)
    for lang in list(items_by_lang.keys()):
        items_by_lang[lang] = items_by_lang[lang][:n]

    if n == 0:
        raise SystemExit("No MLQA samples loaded from the provided files.")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but torch.cuda.is_available() is false.")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    # Optional CLI overrides for common built-in keys.
    for s in specs:
        if s.key == "llama":
            s.model_id = args.llama_model
        elif s.key == "qwen":
            s.model_id = args.qwen_model
        elif s.key == "jais":
            s.model_id = args.arabic_model
        elif s.key == "allam":
            s.model_id = args.arabic_model
        elif s.key == "airavata":
            s.model_id = args.hindi_model
        elif s.key == "swallow":
            s.model_id = args.japanese_model

    monitor = EnergyMonitor(sample_rate_ms=args.sample_rate_ms)
    monitor.start()

    detail_rows: List[Dict[str, object]] = []

    try:
        for spec in specs:
            print(f"Loading model {spec.key}: {spec.model_id}", flush=True)
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    spec.model_id,
                    use_fast=True,
                    trust_remote_code=args.trust_remote_code,
                )
            except Exception as e:
                print(
                    f"  [warn] fast tokenizer load failed for {spec.key}; retrying with slow tokenizer: {e}",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    spec.model_id,
                    use_fast=False,
                    trust_remote_code=args.trust_remote_code,
                )
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_id,
                torch_dtype=dtype,
                device_map=args.device,
                trust_remote_code=args.trust_remote_code,
            )
            model.eval()

            anchor_lang = spec.anchor_lang or spec.native_prompt_lang
            if anchor_lang not in items_by_lang:
                raise SystemExit(
                    f"Anchor language '{anchor_lang}' for model '{spec.key}' has no dataset."
                )
            anchor_items = items_by_lang[anchor_lang]

            conditions: List[Tuple[str, str, List[QAItem]]] = [
                (
                    f"{spec.key}_native",
                    spec.native_prompt_lang,
                    anchor_items,
                )
            ]
            for cmp_lang in spec.compare_langs:
                cond_name = (
                    f"{spec.key}_non_native"
                    if len(spec.compare_langs) == 1
                    else f"{spec.key}_non_native_{cmp_lang}"
                )
                conditions.append((cond_name, cmp_lang, anchor_items))

            for condition, prompt_lang, items in conditions:
                print(f"Running {condition} with {len(items)} samples", flush=True)
                for idx, item in enumerate(items, start=1):
                    monitor.tag_event(f"{condition}_start_{item.qid}")
                    sample = run_single_sample(
                        model=model,
                        tokenizer=tokenizer,
                        device=args.device,
                        item=item,
                        prompt_lang=prompt_lang,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        monitor=monitor,
                    )
                    monitor.tag_event(f"{condition}_end_{item.qid}")
                    sample.update(
                        {
                            "condition": condition,
                            "model_key": spec.key,
                            "model_id": spec.model_id,
                            "prompt_lang": prompt_lang,
                            "sample_index": idx,
                        }
                    )
                    detail_rows.append(sample)

                    if idx % 10 == 0 or idx == len(items):
                        print(f"  {condition}: {idx}/{len(items)}", flush=True)

            del model
            del tokenizer
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

            # Delete cached model files to free disk space between models.
            from huggingface_hub import scan_cache_dir

            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == spec.model_id:
                    shutil.rmtree(repo.repo_path, ignore_errors=True)
                    print(f"  Deleted cache for {spec.model_id}", flush=True)
                    break
    finally:
        monitor.stop()

    summary_rows = summarize(detail_rows)

    detail_csv = args.output_dir / "exp4_local_detail.csv"
    summary_csv = args.output_dir / "exp4_local_summary.csv"
    telemetry_json = args.output_dir / "exp4_local_telemetry.json"
    monitor_meta_json = args.output_dir / "exp4_local_monitor_summary.json"

    write_csv(detail_csv, detail_rows)
    write_csv(summary_csv, summary_rows)
    monitor.save(str(telemetry_json))
    monitor_meta_json.write_text(
        json.dumps(monitor.get_summary(), indent=2), encoding="utf-8"
    )

    print(f"Wrote detail metrics: {detail_csv}")
    print(f"Wrote summary metrics: {summary_csv}")
    print(f"Wrote telemetry trace: {telemetry_json}")
    print(f"Wrote monitor summary: {monitor_meta_json}")


if __name__ == "__main__":
    main()
