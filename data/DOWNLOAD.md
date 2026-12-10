# Dataset Download Instructions

All datasets used in this paper are publicly available. Download them before running any experiments.

---

## FLORES+ (Experiments 1 and 2)

```bash
python - <<'EOF'
from datasets import load_dataset
import json, pathlib

langs = [
    "arb_Arab", "cmn_Hans", "deu_Latn", "eng_Latn", "fin_Latn",
    "fra_Latn", "hin_Deva", "jpn_Jpan", "kor_Hang", "rus_Cyrl",
    "spa_Latn", "tha_Thai", "tur_Latn", "wuu_Hans",
]

out = pathlib.Path("data/flores_plus")
out.mkdir(parents=True, exist_ok=True)

for lang in langs:
    ds = load_dataset("facebook/flores", lang, split="devtest", trust_remote_code=True)
    rows = [{"lang": lang, "text": r["sentence"]} for r in ds]
    (out / f"{lang}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"  {lang}: {len(rows)} sentences")
EOF
```

---

## Belebele (Experiments 3 and 4, primary)

```bash
python - <<'EOF'
from datasets import load_dataset
import json, pathlib

langs = ["arb_Arab", "eng_Latn", "hin_Deva", "jpn_Jpan",
         "kor_Hang", "rus_Cyrl", "tha_Thai", "tur_Latn", "zho_Hans"]

out = pathlib.Path("data/Belebele")
out.mkdir(parents=True, exist_ok=True)

for lang in langs:
    ds = load_dataset("facebook/belebele", lang, split="test", trust_remote_code=True)
    rows = [dict(r) for r in ds]
    (out / f"{lang}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"  {lang}: {len(rows)} items")
EOF
```

---

## MLQA (Experiments 3 and 4, secondary robustness)

Download from the official release:

```bash
mkdir -p data/MLQA
wget -P data/MLQA https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip
unzip data/MLQA/MLQA_V1.zip -d data/MLQA
```

Or via the HuggingFace Hub:

```bash
python - <<'EOF'
from datasets import load_dataset
import json, pathlib

pairs = [("en", "en"), ("en", "zh"), ("zh", "zh")]
out = pathlib.Path("data/MLQA")
out.mkdir(parents=True, exist_ok=True)

for ctx_lang, q_lang in pairs:
    ds = load_dataset("mlqa", f"mlqa.{ctx_lang}.{q_lang}", split="validation")
    fname = f"dev-context-{ctx_lang}-question-{q_lang}.json"
    data = {"data": [{"paragraphs": [{"context": r["context"],
                                       "qas": [{"id": r["id"],
                                                "question": r["question"],
                                                "answers": r["answers"]}]}]}
                     for r in ds]}
    (out / fname).write_text(json.dumps(data, ensure_ascii=False))
    print(f"  {ctx_lang}-{q_lang}: {len(ds)} items")
EOF
```
