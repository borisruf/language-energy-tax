# Derived Results

These files are generated outputs from the experiments reported in *The Language Energy Tax*. Public benchmark source data are not redistributed; see [`../data/DOWNLOAD.md`](../data/DOWNLOAD.md).

## Tokenization and context

- `tokenizer_overhead_comparison.csv`: per-language token overhead relative to English for six tokenizers (Table 1).
- `context_tokenizer_comparison.csv`: mean tokens per parallel FLORES+ sentence and context-budget inputs (Table 2).
- `tokenizer_summary_stats.csv`: aggregate non-English overhead statistics by tokenizer.

## API experiments

Files under `api/` contain judged per-sample outputs and condition summaries for the Azure-served Belebele and MLQA experiments (Experiment 3). Provider-reported prompt and completion tokens are included; hardware energy is not observable for these API calls.

## Local experiments

Files under `local/` contain the fixed-hardware A100 results (Experiment 4):

- `belebele_primary_judge_detail.csv`: 9,000 per-sample rows with token counts, latency, GPU-board Joules, F1, and GPT-4.1-mini labels. The paper analyzes seven model families (7,000 rows); Airavata and Turkcell are retained for provenance but excluded by analysis defaults.
- `belebele_primary_judge_summary.csv`: primary-judge condition summaries.
- `belebele_second_judge_detail.csv`: the same 9,000 rows labeled by the second GPT-4.1 judge.
- `belebele_second_judge_summary.csv`: second-judge condition summaries.
- `judge_agreement.csv`: agreement between GPT-4.1-mini and GPT-4.1 on the seven manuscript model families.
- `million_request_energy_bootstrap.csv`: per-million-request GPU-board kWh estimates with seeded bootstrap intervals.
- `mlqa_detail_judged.csv` and `mlqa_summary.csv`: secondary local MLQA robustness results.

All `judge=-1` values are unresolved outputs and are excluded from judge-based statistics. GPU energy covers board power measured by NVML and excludes CPU, RAM, cooling, and power-conversion overhead.
