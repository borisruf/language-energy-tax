# Dataset Download Instructions

All datasets used in this paper are publicly available. Download them before running any experiments. The scripts below need `pip install datasets`.

---

## FLORES+ (Experiments 1 and 2)

FLORES+ is maintained by the Open Language Data Initiative and is gated on the
Hugging Face Hub: accept the terms at
<https://huggingface.co/datasets/openlanguagedata/flores_plus> and log in
(`huggingface-cli login`) first. The paper uses the 997-sentence `dev` split.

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
    ds = load_dataset("openlanguagedata/flores_plus", lang, split="dev")
    rows = [{"lang": lang, "text": r["text"]} for r in ds]
    (out / f"{lang}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    print(f"  {lang}: {len(rows)} sentences")   # expect 997 each
EOF
```

---

## Belebele (Experiments 3 and 4, primary)

```bash
python - <<'EOF'
from datasets import load_dataset
import json, pathlib

langs = ["arb_Arab", "eng_Latn", "jpn_Jpan", "kor_Hang",
         "rus_Cyrl", "tha_Thai", "zho_Hans"]

out = pathlib.Path("data/Belebele")
out.mkdir(parents=True, exist_ok=True)

for lang in langs:
    ds = load_dataset("facebook/belebele", lang, split="test")
    rows = [dict(r) for r in ds]
    (out / f"{lang}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    print(f"  {lang}: {len(rows)} items")
EOF
```

---

## MLQA (Experiments 3 and 4, secondary robustness)

Download the official release. It contains every file the scripts use,
including `dev-context-ar-question-ar.json` for the local run:

```bash
mkdir -p data/MLQA
wget -P data/MLQA https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip
unzip data/MLQA/MLQA_V1.zip -d data/MLQA
mv data/MLQA/MLQA_V1/dev/*.json data/MLQA/
```
