"""Compare easy and standard presets over 20 seeds. Does not tune either model."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.ml.pipeline import run_detection
from app.ml.ring_eval import evaluate_ring_holdout
from app.ml.synthetic import generate_synthetic_dataset

SEEDS = list(range(1, 21))
EPOCHS = 60


def _summarize(rows: list[dict], model: str, metric: str) -> dict:
    values = [row[model][metric] for row in rows if row[model][metric] is not None]
    if not values:
        return {"mean": None, "worst": None}
    higher_is_better = metric != "unused"
    return {
        "mean": round(float(statistics.mean(values)), 4),
        "worst": round(float(min(values) if higher_is_better else max(values)), 4),
    }


def evaluate_preset(preset: str, out_dir: Path) -> dict:
    account_rows = []
    ring_rows = []
    for seed in SEEDS:
        bundle = generate_synthetic_dataset(seed=seed, preset=preset)
        labels = bundle.accounts[["account_id", "account_label"]]
        hard = set(bundle.accounts.loc[bundle.accounts["is_hard_negative"] == 1, "account_id"])
        result = run_detection(
            transactions=bundle.transactions.drop(columns=["scenario"], errors="ignore"),
            labels=labels,
            hard_negatives=hard,
            model_name="graphsage",
            seed=seed,
            artifact_dir=out_dir / preset / f"seed-{seed}",
        )
        account_rows.append(
            {
                "seed": seed,
                "graphsage": {
                    "precision": result["comparison"]["graphsage"]["test"]["precision"],
                    "recall": result["comparison"]["graphsage"]["test"]["recall"],
                    "pr_auc": result["comparison"]["graphsage"]["test"]["pr_auc"],
                },
                "baseline": {
                    "precision": result["comparison"]["baseline"]["test"]["precision"],
                    "recall": result["comparison"]["baseline"]["test"]["recall"],
                    "pr_auc": result["comparison"]["baseline"]["test"]["pr_auc"],
                },
            }
        )
        ring = evaluate_ring_holdout(
            bundle.transactions.drop(columns=["scenario"], errors="ignore"),
            bundle.accounts,
            seed=seed,
            epochs=EPOCHS,
        )
        ring_rows.append(
            {
                "seed": seed,
                "held_out_ring": ring["held_out_ring"],
                "graphsage": {
                    "precision": ring["graphsage"]["precision"],
                    "recall": ring["graphsage"]["recall"],
                    "pr_auc": ring["graphsage"]["pr_auc"],
                },
                "baseline": {
                    "precision": ring["baseline"]["precision"],
                    "recall": ring["baseline"]["recall"],
                    "pr_auc": ring["baseline"]["pr_auc"],
                },
            }
        )
        print(f"{preset} seed {seed} done", flush=True)
    summary = {"preset": preset, "seeds": SEEDS, "epochs_ring_holdout": EPOCHS, "account_split": {}, "ring_holdout": {}}
    for model in ("graphsage", "baseline"):
        summary["account_split"][model] = {metric: _summarize(account_rows, model, metric) for metric in ("precision", "recall", "pr_auc")}
        summary["ring_holdout"][model] = {metric: _summarize(ring_rows, model, metric) for metric in ("precision", "recall", "pr_auc")}
    summary["account_rows"] = account_rows
    summary["ring_rows"] = ring_rows
    return summary


def main() -> None:
    settings.graphsage_epochs = EPOCHS
    out_dir = Path("/tmp/neurotrace-benchmark")
    report = {
        "note": "Thresholds were selected on validation data only. These figures are synthetic and are not banking accuracy.",
        "easy": evaluate_preset("easy", out_dir),
        "standard": evaluate_preset("standard", out_dir),
    }
    target = ROOT / "reports" / "seed_benchmark.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key]["account_split"] for key in ("easy", "standard")}, indent=2))


if __name__ == "__main__":
    main()
