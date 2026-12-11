# Derived Results

These files are generated outputs from the experiments reported in *The Language Energy Tax*. The full benchmark datasets are not redistributed (see [`../data/DOWNLOAD.md`](../data/DOWNLOAD.md)), but the per-sample files contain benchmark text: Belebele passages, questions, and gold answers (CC BY-SA 4.0) and MLQA gold answers (CC BY-SA 3.0), plus model outputs. See "Data licences" in the top-level README.

## Tokenization and context

- `tokenizer_overhead_comparison.csv`: per-language token overhead relative to English for six tokenizers (Table 1). The `overhead_*` columns are mean tokens per parallel FLORES+ sentence divided by the same tokenizer's English mean. The `whitespace_fertility_*` columns (tokens per whitespace-delimited word) are kept for reference only; they are not comparable across scripts and the paper does not use them.
- `context_tokenizer_comparison.csv`: mean tokens per parallel FLORES+ sentence and context-budget inputs (Table 2).
- `tokenizer_summary_stats.csv`: mean, median, and maximum of the Table 1 overhead across the 13 non-English languages, by tokenizer.

## API experiments

Files under `api/` contain judged per-sample outputs and condition summaries for the Azure-served Belebele and MLQA experiments (Experiment 3). Provider-reported prompt and completion tokens are included; hardware energy is not observable for these API calls.

## Local experiments

Files under `local/` contain the fixed-hardware A100 results (Experiment 4):

- `belebele_primary_judge_detail.csv`: 9,000 per-sample rows with token counts, latency, GPU-board Joules, F1, and GPT-4.1-mini labels. In every native/non-native pair the passage and question are identical (`qa_lang`); only the instruction wrapper language (`prompt_lang`) differs. The paper analyzes seven model families (7,000 rows); Airavata and Turkcell are retained for provenance but excluded by analysis defaults.
- `belebele_primary_judge_summary.csv`: primary-judge condition summaries.
- `belebele_second_judge_detail.csv`: the same 9,000 rows labeled by the second GPT-4.1 judge.
- `belebele_second_judge_summary.csv`: second-judge condition summaries.
- `judge_agreement.csv`: agreement between GPT-4.1-mini and GPT-4.1 on the seven manuscript model families.
- `million_request_energy_bootstrap.csv`: per-million-request GPU-board kWh estimates with seeded bootstrap intervals.
- `energy_decomposition.csv`: per-model two-term regression (prompt and completion tokens), HC3 interval for the non-native indicator, and the decomposition of the native/non-native energy difference, as written by `exp4_energy_decomposition.py`.
- `mlqa_initial_run_detail_judged.csv`: the initial secondary local MLQA run (9,000 rows, nine models). The paper quotes ALLaM, Qwen, EXAONE, and YandexGPT from this file. In this run the outputs of Llama, Swallow, and Typhoon were malformed (Llama and Swallow generated to the 48-token cap), so those three were rerun.
- `mlqa_rerun_detail_judged.csv` and `mlqa_rerun_summary.csv`: the rerun of Llama, Swallow, and Typhoon (3,000 rows). The paper quotes these three models from this file.

In both MLQA files only ALLaM (Arabic) and Qwen (Chinese) read native-language passages; the other models read English passages and differ only in the language of the instruction wrapper (`qa_lang` gives the passage language, `prompt_lang` the wrapper language).

All `judge=-1` values are unresolved outputs and are excluded from judge-based statistics. GPU energy covers board power measured by NVML and excludes CPU, RAM, cooling, and power-conversion overhead.
