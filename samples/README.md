# NeuroTrace evaluation dataset

`neurotrace_fraud_eval.csv` is a labeled synthetic file for testing both detection success and detection failure.

Upload `neurotrace_fraud_eval.csv` on the Data page. Do not upload the key file if you want the app to see only transaction fields. The key is ignored by the model either way, because scenario names are not upload features, but the upload preview is cleaner without them.

| Scenario | Label | What it tests |
| --- | --- | --- |
| `fraud_completed_obvious` | fraud, completed | Shared device, repeated cycle, shared cash-out beneficiary. A detector should usually flag these accounts. |
| `fraud_completed_stealth` | fraud, completed | A few ordinary-looking transfers hidden among retail cover payments. A detector can miss these. |
| `fraud_attempt_failed` | fraud, failed attempt | A single small labeled transfer that never reaches a cash-out account. |
| `family_device_share`, `friend_circle_lookalike` | legitimate | Look-alikes. The friend circle reuses one device, one beneficiary, and a repeated hub pattern, so it can be a false positive. |
| `ordinary_retail`, `merchant_settlement`, `payroll`, `fraud_cover_payment` | legitimate | Ordinary activity that should stay unflagged. |

Regenerate with:

```bash
backend/.venv/bin/python backend/scripts/generate_eval_dataset.py --seed 7
```

These labels describe a simulation. They are not proof of fraud.
