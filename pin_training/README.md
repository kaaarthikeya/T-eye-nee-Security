# pin_training: UCA fine-tuning and INT8 export of Laya

Builds the **UCA model** (`laya.int8.onnx` on the board): Laya fine-tuned on weakly labeled
UCF-Crime Annotation (UCA) captions for three yes/no questions, with its encoder quantized to INT8.

## Scripts

| Script | What it does |
|---|---|
| `prepare.py` | Builds the dataset from `raw/UCFCrime_{Train,Val,Test}.json` + `curated/` + `synthetic/`. Labels come from regex rules and earlier AI-draft annotations (not human-verified). Writes `prepared/*.jsonl` and `prepared/summary.json`. |
| `project.py` | CLI: `prepare`, `check` (hashes, split leakage), `train` (full FP32 fine-tune, 4 epochs, from `convaiinnovations/laya`), `test`, `diagnose`, `all`. Each run goes in `runs/<timestamp>/`. |
| `evaluation.py` | Older copy of the evaluate/metrics helpers in `project.py`. |
| `quantize_encoder.py` | Dynamic INT8 quantization (`quantize_dynamic`, QInt8) of the 112 encoder MatMuls in `int8_export/laya.onnx`, then checks the result against the PyTorch checkpoint. |

## Inputs not in the repo

`raw/`, `curated/`, `synthetic/` (data), `runs/` (checkpoints), `int8_export/`, and a clone of
`laya-export-tools/`. Generated folders are gitignored.

## Each sentence becomes

```json
{"state": {"observation": "<caption>", "site_policy": "<policy text>"},
 "questions": {"is_emergency": ..., "is_expected_activity": ..., "requires_employee_intervention": ...},
 "expected": {"<question>": true/false}}
```

## Known issue found in live testing (2026-11-22)

The `requires_safe_check` rule (falls, "motionless", smoke, blood, …) sets only
`requires_employee_intervention = true` and leaves `is_emergency` and `is_expected_activity`
**unlabeled**, so those questions are dropped for those examples. The UCA model therefore never
learned that a motionless person is an emergency: live, it scored emergency 0.00–0.01 for a person
lying still. See [`REPORT.md`](../REPORT.md) §8.
