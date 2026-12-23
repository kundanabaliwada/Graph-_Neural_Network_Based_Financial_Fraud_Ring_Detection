"""Generate a labeled NeuroTrace file for detection success and failure cases.

The CSV uses the upload schema. Scenario names and expected outcomes live in a
sidecar key so they are never model features. Labels are planted simulation
labels, not findings about real accounts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-03-02T00:00:00Z")
    rows: list[dict] = []
    seq = 1

    retail = [f"ACC-R{i:04d}" for i in range(1, 161)]
    merchants = [f"ACC-M{i:02d}" for i in range(1, 13)]
    obvious = [f"ACC-S{i:02d}" for i in range(1, 9)]
    stealth = [f"ACC-H{i:02d}" for i in range(1, 7)]
    failed = [f"ACC-X{i:02d}" for i in range(1, 6)]
    payroll = "ACC-P001"

    def add(src, dst, amount, when, device, beneficiary, channel, is_fraud, scenario, outcome, expected):
        nonlocal seq
        if src == dst:
            raise ValueError("Self-transfers are not part of this evaluation file.")
        rows.append(
            {
                "transaction_id": f"TXN-E{seq:05d}",
                "timestamp": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_account": src,
                "destination_account": dst,
                "amount": round(float(amount), 2),
                "device_id": device,
                "beneficiary_id": beneficiary,
                "channel": channel,
                "is_fraud": int(is_fraud),
                "scenario": scenario,
                "fraud_outcome": outcome,
                "expected_detection": expected,
            }
        )
        seq += 1

    def when(day: int, hour: int | None = None, minute: int | None = None) -> pd.Timestamp:
        return start + pd.Timedelta(
            days=int(day),
            hours=int(rng.integers(8, 21) if hour is None else hour),
            minutes=int(rng.integers(0, 50) if minute is None else minute),
        )

    for acc in retail:
        for _ in range(int(rng.integers(5, 9))):
            dst = merchants[int(rng.integers(0, len(merchants)))] if rng.random() < 0.6 else retail[int(rng.integers(0, len(retail)))]
            if dst == acc:
                dst = retail[(retail.index(acc) + 5) % len(retail)]
            add(acc, dst, rng.uniform(12, 160), when(int(rng.integers(0, 21))), f"DEV-{acc}", f"BEN-{dst}", "upi", 0, "ordinary_retail", "none", "allow")

    for merchant in merchants:
        for payer in rng.choice(retail, size=18, replace=True):
            add(str(payer), merchant, rng.uniform(12, 160), when(int(rng.integers(0, 21))), f"DEV-{payer}", f"BEN-{merchant}", "card", 0, "merchant_settlement", "none", "allow")

    for employee in retail[:20]:
        add(payroll, employee, rng.uniform(190, 210), when(4, 9), "DEV-ACC-P001", f"BEN-{employee}", "bank_transfer", 0, "payroll", "none", "allow")

    for house in range(6):
        members = retail[house * 3 : house * 3 + 3]
        shared = f"DEV-HOME-{house + 1}"
        for left, right in zip(members, members[1:] + members[:1]):
            add(left, right, rng.uniform(15, 80), when(2 + house, 19), shared, f"BEN-{right}", "upi", 0, "family_device_share", "none", "allow_lookalike")

    circle = retail[40:48]
    for burst in range(4):
        hub = circle[burst % len(circle)]
        for index, src in enumerate(circle):
            if src == hub:
                continue
            add(
                src,
                hub,
                rng.uniform(40, 95),
                when(6 + burst, 1, burst * 5 + index),
                "DEV-CIRCLE-SHARED",
                "BEN-CIRCLE-HUB",
                "wallet",
                0,
                "friend_circle_lookalike",
                "none",
                "allow_lookalike",
            )
        nxt = circle[(burst + 1) % len(circle)]
        add(hub, nxt, rng.uniform(40, 95), when(6 + burst, 2, 10), "DEV-CIRCLE-SHARED", "BEN-CIRCLE-HUB", "upi", 0, "friend_circle_lookalike", "none", "allow_lookalike")

    # Obvious completed ring: shared devices, repeated pairs, a cycle, and a shared cash-out beneficiary.
    for burst in range(4):
        for index, src in enumerate(obvious):
            dst = obvious[(index + 1) % len(obvious)]
            device = "DEV-S-SHARED" if index % 2 == 0 else f"DEV-{src}"
            add(
                src,
                dst,
                rng.uniform(70, 140),
                when(3 + burst, 1, burst * 7 + index),
                device,
                "BEN-CASHOUT-S",
                "wallet",
                1,
                "fraud_completed_obvious",
                "completed",
                "flag",
            )
    for src in obvious:
        for _ in range(4):
            dst = merchants[int(rng.integers(0, len(merchants)))]
            add(src, dst, rng.uniform(12, 90), when(int(rng.integers(0, 21))), f"DEV-{src}", f"BEN-{dst}", "card", 0, "fraud_cover_payment", "none", "allow")

    # Stealth completed fraud: each account mostly behaves like ordinary retail.
    # Only three single transfers are labeled fraud, with unique devices and ordinary amounts.
    stealth_pairs = [(stealth[0], stealth[1]), (stealth[2], stealth[3]), (stealth[4], stealth[5])]
    for index, (src, dst) in enumerate(stealth_pairs):
        add(
            src,
            dst,
            rng.uniform(18, 42),
            when(8 + index * 4, 15, 12),
            f"DEV-{src}",
            f"BEN-{dst}",
            "upi",
            1,
            "fraud_completed_stealth",
            "completed",
            "uncertain",
        )
    for src in stealth:
        for _ in range(int(rng.integers(10, 14))):
            dst = merchants[int(rng.integers(0, len(merchants)))] if rng.random() < 0.55 else retail[int(rng.integers(0, len(retail)))]
            add(src, dst, rng.uniform(12, 160), when(int(rng.integers(0, 21))), f"DEV-{src}", f"BEN-{dst}", "card", 0, "fraud_cover_payment", "none", "allow")

    # Failed fraud attempts: one small labeled transfer, then ordinary retail-like cover activity.
    for attempt, src in enumerate(failed):
        dst = failed[(attempt + 1) % len(failed)]
        add(
            src,
            dst,
            rng.uniform(14, 28),
            when(12, 16, attempt),
            f"DEV-{src}",
            f"BEN-{dst}",
            "upi",
            1,
            "fraud_attempt_failed",
            "failed",
            "uncertain",
        )
    for src in failed:
        for _ in range(int(rng.integers(10, 14))):
            dst = retail[int(rng.integers(0, len(retail)))]
            add(src, dst, rng.uniform(12, 140), when(int(rng.integers(0, 21))), f"DEV-{src}", f"BEN-{dst}", "upi", 0, "fraud_cover_payment", "none", "allow")

    frame = pd.DataFrame(rows).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    upload = frame.drop(columns=["scenario", "fraud_outcome", "expected_detection"])
    key = frame[["transaction_id", "scenario", "fraud_outcome", "expected_detection", "is_fraud", "source_account", "destination_account"]]
    fraud_accounts = sorted(
        set(frame.loc[frame["is_fraud"] == 1, "source_account"]).union(frame.loc[frame["is_fraud"] == 1, "destination_account"])
    )
    meta = {
        "seed": seed,
        "name": "NeuroTrace fraud success and failure evaluation",
        "rows": int(len(upload)),
        "fraud_rows": int((upload["is_fraud"] == 1).sum()),
        "legitimate_rows": int((upload["is_fraud"] == 0).sum()),
        "fraud_accounts": fraud_accounts,
        "scenarios": frame["scenario"].value_counts().to_dict(),
        "label_rule": (
            "is_fraud=1 marks a planted completed fraud transfer or a planted failed fraud attempt. "
            "Cover payments and ordinary activity are 0. An uploaded account becomes positive if it sends or receives a fraud-labeled row."
        ),
        "limitations": (
            "These are simulated labels for testing NeuroTrace. They are not evidence that a real account committed fraud. "
            "expected_detection is a test intention, not a measured model result."
        ),
    }
    return upload, key, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "samples")
    args = parser.parse_args()
    upload, key, meta = generate(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    upload.to_csv(args.out / "neurotrace_fraud_eval.csv", index=False)
    key.to_csv(args.out / "neurotrace_fraud_eval_key.csv", index=False)
    (args.out / "neurotrace_fraud_eval_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("rows", "fraud_rows", "legitimate_rows", "scenarios")}, indent=2))


if __name__ == "__main__":
    main()
