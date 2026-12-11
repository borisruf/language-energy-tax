# The Language Energy Tax

Code and derived results for:

> Boris Ruf and Marcin Detyniecki. **The Language Energy Tax: Tokenization,
> Prompt Language, and Inference Cost in Multilingual LLMs.** Proceedings of the
> 41st AAAI Conference on Artificial Intelligence (AAAI-27), AI for Social
> Impact Track, 2027.

This repository contains the portable code for all four experiments, the
LLM-as-judge evaluation, and the derived CSV files needed to reproduce the
reported analyses. Model weights and the full benchmark datasets are not
redistributed; the per-sample result files do contain benchmark text (see
[Data licences](#data-licences)).

---

## Contents

| File | Paper section | Description |
|---|---|---|
| `exp1_fertility_survey.py` | §Experiment 1 | Per-language token statistics on parallel FLORES+ sentences (overhead vs. English) |
| `exp1_run_tokenizer_matrix.py` | §Experiment 1 | Batch runner: all 14 languages × 6 tokenizers |
| `exp1_aggregate_results.py` | §Experiment 1 | Aggregate CSV outputs into comparison tables |
| `exp2_context_saturation.py` | §Experiment 2 | Context-window saturation analysis (average tokens/document) |
| `exp3_api_belebele.py` | §Experiment 3 | API native/non-native benchmark — Belebele (primary) |
| `exp3_api_mlqa.py` | §Experiment 3 | API native/non-native benchmark — MLQA (robustness) |
| `exp4_local_belebele.py` | §Experiment 4 | Local GPU inference with NVML energy telemetry — Belebele |
| `exp4_local_mlqa.py` | §Experiment 4 | Local GPU inference with NVML energy telemetry — MLQA (secondary) |
| `exp4_belebele_matrix.example.json`, `exp4_mlqa_matrix.example.json` | §Models Used | Model/dataset matrices for the two local scripts |
| `exp4_energy_decomposition.py` | §Experiment 4 | Per-model prefill/decode regression with HC3 robust inference |
| `energy_monitor.py` | §Experiment 4 | NVML power sampler (10 ms interval, Joule integration) |
| `llm_judge.py` | §LLM-as-Judge | Binary semantic-equivalence judge via Azure/OpenAI models |
| `judge_audit.py` | §LLM-as-Judge | Per-language F1/judge consistency audit |
| `judge_agreement.py` | §LLM-as-Judge | Raw agreement and Cohen's kappa between two binary judges |
| `bootstrap_ci.py` | §Statistical reporting | 95% bootstrap CIs (10,000 resamples, percentile method) |
| `model_config.example.json` | §Implementation details | Azure OpenAI configuration template |
| `data/DOWNLOAD.md` | §Data | Dataset download instructions (FLORES+, Belebele, MLQA) |

---

## Setup

**Python 3.10+** is required.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**API key** (Experiments 3 and judge only):

```bash
export AZURE_OPENAI_API_KEY=<your-key>
```

**Model config** (Experiments 3 and judge):

```bash
cp model_config.example.json model_config.json
# Edit model_config.json with your Azure endpoint and deployment names
```

---

## Data

Download all datasets before running experiments. See `data/DOWNLOAD.md` for
step-by-step instructions. Expected layout after download:

```
data/
  flores_plus/          # 14 × .jsonl files
  Belebele/             # .jsonl files, one per language
  MLQA/                 # dev-context-*-question-*.json files
```

The repository includes derived outputs under `results/`:

```text
results/
  tokenizer_overhead_comparison.csv
  context_tokenizer_comparison.csv
  tokenizer_summary_stats.csv
  api/                    # Experiment 3 judged detail and summary CSVs
  local/                  # Experiment 4, judge, decomposition, and CI CSVs
```

---

## Experiment 1 — Cross-Language Tokenization Survey

Reproduces Table 1 (overhead vs. English, Ω_ℓ,T) and the context-budget
numbers reported in Table 2. Ω is the mean number of tokens per parallel
FLORES+ sentence divided by the same tokenizer's English mean, so it needs no
word segmentation. The scripts also write a whitespace-based tokens-per-word
fertility for reference; it is not comparable across scripts (CJK and Thai
have no whitespace word boundaries) and the paper does not use it.

**Single tokenizer, single language file:**

```bash
python exp1_fertility_survey.py \
    --input data/flores_plus/eng_Latn.jsonl \
    --output results/fertility_o200k_eng.csv \
    --tiktoken o200k_base
```

**All 14 languages × 6 tokenizers (batch):**

```bash
python exp1_run_tokenizer_matrix.py \
    --input data/flores_plus \
    --output-dir results/tokenizers
```

Supported `--tiktoken` values: `o200k_base`, `cl100k_base`.
Supported `--hf-tokenizer` values (HuggingFace model IDs):
- Qwen2.5: `Qwen/Qwen2.5-7B-Instruct`
- Llama 3: `meta-llama/Meta-Llama-3-8B-Instruct`
- BLOOM: `bigscience/bloom-560m`
- DeepSeek: `deepseek-ai/deepseek-llm-7b-base`

**Aggregate into comparison tables:**

```bash
python exp1_aggregate_results.py --results-dir results
# Writes results/tokenizer_overhead_comparison.csv   (Table 1)
#         results/context_tokenizer_comparison.csv    (Table 2)
#         results/tokenizer_summary_stats.csv
```

---

## Experiment 2 — Context Saturation

```bash
python exp2_context_saturation.py \
    --input data/flores_plus \
    --output results/context_saturation.csv \
    --tiktoken o200k_base
```

---

## Experiment 3 — API Native/Non-Native Inference

Requires `model_config.json` with valid Azure OpenAI credentials.
Temperature is fixed at 0 and max tokens = 48 for both benchmarks. Each model
answers the same passage and question twice: once with the instruction wrapper
(system prompt, field labels, answer instruction) in its native language and
once with the wrapper in the comparison language. Each script runs all four
conditions of the paper: `en_model` with EN and ZH wrappers on English items,
and `zh_model` with ZH and AR wrappers on Chinese items.

**Belebele (primary):**

```bash
python exp3_api_belebele.py \
    --belebele-en data/Belebele/eng_Latn.jsonl \
    --belebele-zh data/Belebele/zho_Hans.jsonl \
    --model-config model_config.json \
    --output-dir results/exp3_belebele \
    --limit 500
```

**MLQA (robustness):**

```bash
python exp3_api_mlqa.py \
    --mlqa-en data/MLQA/dev-context-en-question-en.json \
    --mlqa-zh data/MLQA/dev-context-zh-question-zh.json \
    --model-config model_config.json \
    --output-dir results/exp3_mlqa \
    --limit 500
```

---

## Experiment 4 — Local GPU Inference with Energy Telemetry

Requires a CUDA GPU with NVML support (tested on NVIDIA A100).
Models are loaded from HuggingFace Hub in bfloat16.

The model and dataset matrix is read from a JSON config. The example configs
list the seven models reported in the paper with their native and comparison
languages; `--models` selects a subset by key.

**Belebele (primary):**

```bash
python exp4_local_belebele.py \
    --experiment-config exp4_belebele_matrix.example.json \
    --output-dir results/exp4_belebele \
    --limit 500 \
    --hf-token <your_token>
```

**MLQA (secondary):**

```bash
python exp4_local_mlqa.py \
    --experiment-config exp4_mlqa_matrix.example.json \
    --output-dir results/exp4_mlqa \
    --limit 500 \
    --hf-token <your_token>
```

As in Experiment 3, the passage and question stay in the dataset language and
only the instruction wrapper changes between the native and non-native
condition. MLQA has no Korean, Japanese, Thai, or Russian split, so EXAONE,
Swallow, Typhoon, and YandexGPT read English MLQA passages (`anchor_lang: en`);
only ALLaM (Arabic) and Qwen (Chinese) read native-language passages.

The Belebele results in the paper used `Llama-3.1-Swallow-8B-Instruct-v0.1`;
the MLQA runs used `v0.3`. Both example configs record the version used.

The energy monitor (`energy_monitor.py`) samples GPU power every 10 ms via NVML
and integrates using the trapezoidal rule to report Joules per sample.

**Output files per run:**

| File | Contents |
|---|---|
| `*_detail.csv` | Per-sample: tokens, latency (s), energy (J), F1, prediction |
| `*_summary.csv` | Per-condition aggregates (mean ± CI) |
| `*_telemetry.json` | Raw NVML power trace |

**Energy decomposition:**

```bash
python exp4_energy_decomposition.py \
  results/local/belebele_primary_judge_detail.csv \
  --output results/local/energy_decomposition.csv
```

**Local MLQA figures quoted in the paper** come from two files (see
`results/README.md`): Llama, Swallow, and Typhoon from
`results/local/mlqa_rerun_detail_judged.csv`, and ALLaM, Qwen, EXAONE, and
YandexGPT from `results/local/mlqa_initial_run_detail_judged.csv`.

---

## LLM-as-Judge Evaluation

Computes Judge Acc (binary semantic equivalence) for Belebele or MLQA detail CSVs.
Results are cached by a hash of (sample_id, prediction, gold_answer) so reruns
are fast.

```bash
python llm_judge.py \
  --detail-csv results/local/belebele_primary_judge_detail.csv \
    --benchmark belebele \
    --belebele-dir data/Belebele \
    --output-dir results/judge/belebele_llama_en_zh \
    --model-config model_config.json \
    --judge-deployment gpt-4.1-mini
```

  For a second Azure judge, use a separate output directory and override the
  configured deployment explicitly, for example
  `--judge-deployment gpt-4.1`. Never reuse a cache across judge models.

  Reproduce the reported second-judge agreement (Airavata and Turkcell are
  excluded by default to match the seven manuscript models):

  ```bash
  python judge_agreement.py \
    results/local/belebele_primary_judge_detail.csv \
    results/local/belebele_second_judge_detail.csv \
    --output results/local/judge_agreement.csv
  ```

  Reproduce the per-language F1/judge consistency check:

  ```bash
  python judge_audit.py results/local/belebele_primary_judge_detail.csv
  ```

---

## Bootstrap Confidence Intervals

Computes per-condition 95% bootstrap CIs (10,000 resamples, percentile method,
seed 42). Metrics absent from a given detail CSV are skipped.

```bash
python bootstrap_ci.py results/local/belebele_primary_judge_detail.csv \
  --output results/local/belebele_bootstrap.csv
```

The per-million-request energy intervals (kWh = Joules / 3.6) are regenerated
with:

```bash
python bootstrap_ci.py results/local/belebele_primary_judge_detail.csv \
  --metrics gpu_joules \
  --output results/local/million_request_energy_bootstrap.csv
```

---

## Reproducibility Notes

- All inference uses **temperature = 0**. Local generation is greedy; API
  generation is near-deterministic but may still vary across provider runs.
- 500 samples per language/model condition are drawn with a fixed ordering.
- API experiments use Azure OpenAI deployment identifiers; provider-side
  changes after submission may affect exact token counts but not the direction
  of effects.
- Local experiments were run on a single NVIDIA A100 80 GB GPU node.
  NVML telemetry captures GPU-board power only (CPU, memory, and cooling
  are excluded), consistent with the scope described in the paper.
- Judge evaluation uses `gpt-4.1-mini` with temperature 0 and max 3 completion
  tokens; only `0` or `1` responses are accepted. The second-judge audit uses
  `gpt-4.1`.

## Citation

```bibtex
@inproceedings{ruf2027language,
  title     = {The Language Energy Tax: Tokenization, Prompt Language, and
               Inference Cost in Multilingual LLMs},
  author    = {Ruf, Boris and Detyniecki, Marcin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Original code is released under the MIT License (`LICENSE`). Downloaded
datasets and model weights remain subject to their upstream licenses.

## Data licences

The MIT License does not cover benchmark text. The per-sample CSV files under
`results/api/` and `results/local/` contain passages, questions, and gold
answers from Belebele and gold answers from MLQA, together with model outputs
that may quote them. That text is redistributed under the licences of its
sources, with attribution:

- **Belebele** (Bandarkar et al., ACL 2024), CC BY-SA 4.0,
  <https://huggingface.co/datasets/facebook/belebele>
- **MLQA** (Lewis et al., ACL 2020), CC BY-SA 3.0,
  <https://github.com/facebookresearch/MLQA>

The tokenizer tables are aggregate counts over **FLORES+** (Open Language Data
Initiative, CC BY-SA 4.0); no FLORES+ text is included. Model outputs remain
subject to the terms of the respective model licences.
