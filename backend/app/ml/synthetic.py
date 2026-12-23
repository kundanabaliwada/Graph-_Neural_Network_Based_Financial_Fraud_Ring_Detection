"""Deterministic synthetic payment graph with planted fraud scenarios.

Labels are scenario labels created by this generator. They are not evidence of
real-world criminality. Ground-truth columns are stored separately from model
features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


CHANNELS = ("upi", "card", "wallet", "bank_transfer")


@dataclass
class SyntheticBundle:
    transactions: pd.DataFrame
    accounts: pd.DataFrame
    meta: dict


def generate_synthetic_dataset(
    seed: int = 42,
    n_retail: int = 260,
    n_merchants: int = 16,
    n_rings: int = 4,
    ring_size: int = 8,
    preset: str = "easy",
) -> SyntheticBundle:
    if preset == "standard":
        return _generate_standard(seed=seed, n_retail=n_retail, n_merchants=n_merchants)
    if preset != "easy":
        raise ValueError("preset must be easy or standard.")
    return _generate_easy(seed, n_retail, n_merchants, n_rings, ring_size)


def _generate_easy(
    seed: int,
    n_retail: int,
    n_merchants: int,
    n_rings: int,
    ring_size: int,
) -> SyntheticBundle:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05T00:00:00Z")

    retail_ids = [f"ACC-R{i:04d}" for i in range(1, n_retail + 1)]
    merchant_ids = [f"ACC-M{i:04d}" for i in range(1, n_merchants + 1)]
    ring_members: list[list[str]] = []
    fraud_ids: list[str] = []
    for ring_idx in range(n_rings):
        members = [f"ACC-F{ring_idx + 1}{j:02d}" for j in range(1, ring_size + 1)]
        ring_members.append(members)
        fraud_ids.extend(members)

    account_rows = []
    device_of: dict[str, str] = {}
    for i, acc in enumerate(retail_ids, start=1):
        device_of[acc] = f"DEV-R{i:04d}"
        account_rows.append(
            {
                "account_id": acc,
                "role": "retail",
                "is_hard_negative": 0,
                "ring_id": "",
                "home_device": device_of[acc],
            }
        )
    for i, acc in enumerate(merchant_ids, start=1):
        device_of[acc] = f"DEV-M{i:04d}"
        account_rows.append(
            {
                "account_id": acc,
                "role": "merchant_hard_negative",
                "is_hard_negative": 1,
                "ring_id": "",
                "home_device": device_of[acc],
            }
        )
    for ring_idx, members in enumerate(ring_members, start=1):
        shared = [f"DEV-F{ring_idx}A", f"DEV-F{ring_idx}B"]
        for j, acc in enumerate(members):
            device_of[acc] = shared[j % 2]
            account_rows.append(
                {
                    "account_id": acc,
                    "role": "fraud_ring",
                    "is_hard_negative": 0,
                    "ring_id": f"RING-{ring_idx}",
                    "home_device": device_of[acc],
                }
            )

    txns: list[dict] = []
    txn_seq = 1

    def add_txn(
        src: str,
        dst: str,
        amount: float,
        when: pd.Timestamp,
        device: str,
        beneficiary: str,
        channel: str,
        is_fraud: int,
        scenario: str,
    ) -> None:
        nonlocal txn_seq
        txns.append(
            {
                "transaction_id": f"TXN-{txn_seq:06d}",
                "timestamp": when.isoformat().replace("+00:00", "Z"),
                "source_account": src,
                "destination_account": dst,
                "amount": round(float(amount), 2),
                "device_id": device,
                "beneficiary_id": beneficiary,
                "channel": channel,
                "is_fraud": int(is_fraud),
                "scenario": scenario,
            }
        )
        txn_seq += 1

    # Some legitimate households share a device, so a shared device is not itself a fraud label.
    for i in range(0, n_retail - 1, 7):
        device_of[retail_ids[i + 1]] = device_of[retail_ids[i]]

    # Normal retail activity: mixed amounts, merchant payments, and occasional night transfers.
    for acc in retail_ids:
        n_tx = int(rng.integers(5, 14))
        for _ in range(n_tx):
            day = int(rng.integers(0, 28))
            hour = int(rng.choice([1, 2, 9, 11, 13, 15, 18, 20, 23]))
            minute = int(rng.integers(0, 60))
            when = start + pd.Timedelta(days=day, hours=int(hour), minutes=minute)
            if rng.random() < 0.62:
                dst = merchant_ids[int(rng.integers(0, n_merchants))]
                amount = float(rng.uniform(9, 210))
                beneficiary = f"BEN-{dst}"
            else:
                dst = retail_ids[int(rng.integers(0, n_retail))]
                if dst == acc:
                    dst = retail_ids[(retail_ids.index(acc) + 1) % n_retail]
                amount = float(rng.uniform(8, 120))
                beneficiary = f"BEN-{dst}"
            channel = CHANNELS[int(rng.integers(0, len(CHANNELS)))]
            add_txn(acc, dst, amount, when, device_of[acc], beneficiary, channel, 0, "normal_retail")

    # Hard negatives: legitimate high-activity merchants receiving many payments.
    # They are busy, but they do not share devices with fraud rings.
    for merchant in merchant_ids:
        extra = int(rng.integers(18, 28))
        payers = rng.choice(retail_ids, size=extra, replace=True)
        for payer in payers:
            day = int(rng.integers(0, 28))
            hour = int(rng.integers(9, 20))
            when = start + pd.Timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)))
            amount = float(rng.uniform(20, 240))
            add_txn(
                str(payer),
                merchant,
                amount,
                when,
                device_of[str(payer)],
                f"BEN-{merchant}",
                "card",
                0,
                "merchant_settlement",
            )

    # Planted rings: shared devices, repeated small transfers into a mule,
    # then a cash-out. Individual amounts stay inside a normal-looking band.
    for ring_idx, members in enumerate(ring_members, start=1):
        collector = members[0]
        cashout = members[1]
        mule = members[2]
        ring_device = device_of[collector]
        beneficiary = f"BEN-CASH{ring_idx}"
        base_day = 4 + ring_idx
        # Outer members look closer to ordinary retail users; the ring signal is the path.
        for step, src in enumerate(members[3:]):
            bursts = 2 if step % 2 == 0 else 3
            for burst in range(bursts):
                when = start + pd.Timedelta(
                    days=base_day + burst + int(rng.integers(0, 3)),
                    hours=int(rng.choice([10, 12, 16, 19, 22])),
                    minutes=7 * step + burst,
                )
                amount = float(rng.uniform(16, 88))
                add_txn(
                    src,
                    mule,
                    amount,
                    when,
                    device_of[src] if rng.random() < 0.7 else ring_device,
                    f"BEN-{mule}",
                    "wallet",
                    1,
                    f"ring_{ring_idx}_fan_in",
                )
        for burst in range(3):
            when = start + pd.Timedelta(days=base_day + burst, hours=15, minutes=11)
            add_txn(
                mule,
                collector,
                float(rng.uniform(30, 95)),
                when,
                device_of[mule],
                f"BEN-{collector}",
                "wallet",
                1,
                f"ring_{ring_idx}_layer",
            )
            add_txn(
                collector,
                cashout,
                float(rng.uniform(28, 90)),
                when + pd.Timedelta(minutes=18),
                ring_device,
                beneficiary,
                "bank_transfer",
                1,
                f"ring_{ring_idx}_cashout",
            )
        # Cover traffic and ordinary merchant payments so local account stats overlap retail users.
        for src in members:
            for _ in range(int(rng.integers(3, 7))):
                dst = merchant_ids[int(rng.integers(0, n_merchants))]
                when = start + pd.Timedelta(
                    days=int(rng.integers(0, 28)),
                    hours=int(rng.integers(9, 20)),
                    minutes=int(rng.integers(0, 40)),
                )
                add_txn(src, dst, float(rng.uniform(12, 140)), when, device_of[src], f"BEN-{dst}", "card", 0, "ring_cover")

    transactions = pd.DataFrame(txns).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

    fraud_accounts = set()
    fraud_tx = transactions[transactions["is_fraud"] == 1]
    fraud_accounts.update(fraud_tx["source_account"].tolist())
    fraud_accounts.update(fraud_tx["destination_account"].tolist())

    accounts = pd.DataFrame(account_rows)
    accounts["account_label"] = accounts["account_id"].map(lambda acc: 1 if acc in fraud_accounts else 0)
    # Hard-negative merchants must remain negative even if a cover payment touched them.
    accounts.loc[accounts["is_hard_negative"] == 1, "account_label"] = 0

    meta = {
        "seed": seed,
        "preset": "easy",
        "generator": "neurotrace-synthetic-v1",
        "n_transactions": int(len(transactions)),
        "n_accounts": int(len(accounts)),
        "n_fraud_transactions": int((transactions["is_fraud"] == 1).sum()),
        "n_fraud_accounts": int(accounts["account_label"].sum()),
        "n_hard_negatives": int(accounts["is_hard_negative"].sum()),
        "label_rule": (
            "A transaction is labeled is_fraud=1 only when this generator plants it "
            "inside a coordinated ring scenario. An account label is 1 when the account "
            "sent or received at least one planted fraud transaction, except legitimate "
            "high-activity merchants, which are forced to label 0 and marked hard negatives."
        ),
        "limitations": (
            "These labels describe a planted simulation. They are not proof that any "
            "real account committed fraud. Metrics on this dataset do not estimate "
            "production banking accuracy."
        ),
    }
    return SyntheticBundle(transactions=transactions, accounts=accounts, meta=meta)


def _generate_standard(seed: int, n_retail: int, n_merchants: int) -> SyntheticBundle:
    """Harder preset: legitimate look-alikes and less obvious rings. Still deterministic."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05T00:00:00Z")
    retail_ids = [f"ACC-R{i:04d}" for i in range(1, n_retail + 1)]
    merchant_ids = [f"ACC-M{i:04d}" for i in range(1, n_merchants + 1)]
    ring_sizes = [8, 6, 9, 5]
    ring_members = []
    for ring_idx, size in enumerate(ring_sizes, start=1):
        ring_members.append([f"ACC-F{ring_idx}{j:02d}" for j in range(1, size + 1)])

    account_rows = []
    device_of: dict[str, str] = {}
    for i, acc in enumerate(retail_ids, start=1):
        device_of[acc] = f"DEV-R{i:04d}"
        account_rows.append({"account_id": acc, "role": "retail", "is_hard_negative": 0, "ring_id": "", "home_device": device_of[acc]})
    for i, acc in enumerate(merchant_ids, start=1):
        device_of[acc] = f"DEV-M{i:04d}"
        account_rows.append({"account_id": acc, "role": "merchant_hard_negative", "is_hard_negative": 1, "ring_id": "", "home_device": device_of[acc]})

    employers = ["ACC-P001", "ACC-P002"]
    landlords = ["ACC-L001", "ACC-L002"]
    for acc in employers + landlords:
        device_of[acc] = f"DEV-{acc}"
        account_rows.append({"account_id": acc, "role": "legitimate_hub", "is_hard_negative": 1, "ring_id": "", "home_device": device_of[acc]})

    for ring_idx, members in enumerate(ring_members, start=1):
        shared = ring_idx in {1, 3}
        for j, acc in enumerate(members):
            device_of[acc] = f"DEV-F{ring_idx}{'A' if j % 2 == 0 else 'B'}" if shared else f"DEV-{acc}"
            account_rows.append({"account_id": acc, "role": "fraud_ring", "is_hard_negative": 0, "ring_id": f"RING-{ring_idx}", "home_device": device_of[acc]})

    txns: list[dict] = []
    txn_seq = 1

    def add_txn(src, dst, amount, when, device, beneficiary, channel, is_fraud, scenario) -> None:
        nonlocal txn_seq
        txns.append({
            "transaction_id": f"TXN-{txn_seq:06d}",
            "timestamp": when.isoformat().replace("+00:00", "Z"),
            "source_account": src,
            "destination_account": dst,
            "amount": round(float(amount), 2),
            "device_id": device,
            "beneficiary_id": beneficiary,
            "channel": channel,
            "is_fraud": int(is_fraud),
            "scenario": scenario,
        })
        txn_seq += 1

    def hour() -> int:
        return int(rng.integers(8, 22))

    households = []
    for start_idx in range(0, min(len(retail_ids) - 3, 36), 6):
        home = retail_ids[start_idx:start_idx + 3]
        shared_device = device_of[home[0]]
        for acc in home:
            device_of[acc] = shared_device
        households.append(home)
    for row in account_rows:
        if row["account_id"] in device_of and row["role"] == "retail":
            row["home_device"] = device_of[row["account_id"]]

    for home in households:
        for burst in range(3):
            for left, right in zip(home, home[1:] + home[:1]):
                when = start + pd.Timedelta(days=1 + burst * 7, hours=hour(), minutes=int(rng.integers(0, 50)))
                add_txn(left, right, float(rng.uniform(8, 180)), when, device_of[left], f"BEN-{right}", "upi", 0, "family_share")

    for acc in retail_ids:
        for _ in range(int(rng.integers(4, 10))):
            when = start + pd.Timedelta(days=int(rng.integers(0, 28)), hours=hour(), minutes=int(rng.integers(0, 60)))
            dst = merchant_ids[int(rng.integers(0, n_merchants))] if rng.random() < 0.55 else retail_ids[int(rng.integers(0, n_retail))]
            if dst == acc:
                dst = retail_ids[(retail_ids.index(acc) + 3) % n_retail]
            add_txn(acc, dst, float(rng.uniform(8, 180)), when, device_of[acc], f"BEN-{dst}", CHANNELS[int(rng.integers(0, 4))], 0, "normal_retail")

    for merchant in merchant_ids:
        for payer in rng.choice(retail_ids, size=int(rng.integers(16, 26)), replace=True):
            when = start + pd.Timedelta(days=int(rng.integers(0, 28)), hours=hour(), minutes=int(rng.integers(0, 60)))
            add_txn(str(payer), merchant, float(rng.uniform(8, 180)), when, device_of[str(payer)], f"BEN-{merchant}", "card", 0, "merchant_settlement")

    employees = retail_ids[: min(24, len(retail_ids))]
    for employer in employers:
        for month_day in (5, 19):
            for employee in employees:
                when = start + pd.Timedelta(days=month_day, hours=9, minutes=int(rng.integers(0, 20)))
                add_txn(employer, employee, float(rng.uniform(180, 220)), when, device_of[employer], f"BEN-{employee}", "bank_transfer", 0, "payroll")

    for landlord in landlords:
        offset = 30 if landlord.endswith("1") else 38
        tenants = retail_ids[offset:offset + 8]
        for tenant in tenants:
            when = start + pd.Timedelta(days=2, hours=11, minutes=int(rng.integers(0, 30)))
            add_txn(tenant, landlord, float(rng.uniform(90, 110)), when, device_of[tenant], f"BEN-{landlord}", "upi", 0, "rent_split")

    collectors = retail_ids[50:54] if len(retail_ids) >= 66 else retail_ids[:4]
    group = retail_ids[54:66] if len(retail_ids) >= 66 else retail_ids[4:16]
    for step, collector in enumerate(collectors):
        for member in group:
            when = start + pd.Timedelta(days=6 + step * 5, hours=18, minutes=int(rng.integers(0, 40)))
            add_txn(member, collector, float(rng.uniform(20, 28)), when, device_of[member], f"BEN-{collector}", "wallet", 0, "group_collection")

    # Legitimate circles reuse the same transfer shape as a ring and stay labeled normal.
    circle_starts = [idx for idx in (66, 74) if idx + 8 <= len(retail_ids)]
    for circle_idx, start_idx in enumerate(circle_starts, start=1):
        members = retail_ids[start_idx:start_idx + 8]
        if len(members) < 8:
            continue
        for burst in range(3):
            hub = members[burst % len(members)]
            for src in members:
                if src == hub or rng.random() < 0.35:
                    continue
                when = start + pd.Timedelta(days=4 + burst * 4, hours=hour(), minutes=int(rng.integers(0, 50)))
                add_txn(src, hub, float(rng.uniform(8, 180)), when, device_of[src], f"BEN-{hub}", "wallet", 0, f"friend_circle_{circle_idx}")
            nxt = members[(burst + 1) % len(members)]
            when = start + pd.Timedelta(days=5 + burst * 4, hours=hour(), minutes=15)
            add_txn(hub, nxt, float(rng.uniform(8, 180)), when, device_of[hub], f"BEN-{nxt}", "upi", 0, f"friend_circle_{circle_idx}")

    for ring_idx, members in enumerate(ring_members, start=1):
        base_day = 3 + ring_idx * 2
        sent_fraud = set()
        for burst in range(4):
            mule = members[(burst + ring_idx) % len(members)]
            collector = members[(burst + ring_idx + 1) % len(members)]
            cashout = members[(burst + ring_idx + 2) % len(members)]
            eligible = [src for src in members if src not in {mule, collector, cashout}]
            chosen = [src for src in eligible if rng.random() < 0.55]
            if not chosen and eligible:
                chosen = [eligible[burst % len(eligible)]]
            for src in chosen:
                when = start + pd.Timedelta(days=base_day + burst * 3, hours=hour(), minutes=int(rng.integers(0, 50)))
                add_txn(src, mule, float(rng.uniform(8, 180)), when, device_of[src], f"BEN-{mule}", "wallet", 1, f"ring_{ring_idx}_slow_fan_in")
                sent_fraud.add(src)
            when = start + pd.Timedelta(days=base_day + burst * 3 + 1, hours=hour(), minutes=12)
            add_txn(mule, collector, float(rng.uniform(8, 180)), when, device_of[mule], f"BEN-{collector}", "upi", 1, f"ring_{ring_idx}_rotate")
            add_txn(collector, cashout, float(rng.uniform(8, 180)), when + pd.Timedelta(hours=9), device_of[collector], f"BEN-{cashout}", "bank_transfer", 1, f"ring_{ring_idx}_cashout")
            sent_fraud.update({mule, collector})
        for src in members:
            if src not in sent_fraud:
                dst = members[(members.index(src) + 1) % len(members)]
                when = start + pd.Timedelta(days=20, hours=hour(), minutes=8)
                add_txn(src, dst, float(rng.uniform(8, 180)), when, device_of[src], f"BEN-{dst}", "wallet", 1, f"ring_{ring_idx}_quiet")
        for src in members:
            for _ in range(int(rng.integers(6, 12))):
                if rng.random() < 0.45:
                    dst = retail_ids[int(rng.integers(0, n_retail))]
                    channel = CHANNELS[int(rng.integers(0, 4))]
                else:
                    dst = merchant_ids[int(rng.integers(0, n_merchants))]
                    channel = "card"
                when = start + pd.Timedelta(days=int(rng.integers(0, 28)), hours=hour(), minutes=int(rng.integers(0, 40)))
                add_txn(src, dst, float(rng.uniform(8, 180)), when, device_of[src], f"BEN-{dst}", channel, 0, "ring_cover")

    transactions = pd.DataFrame(txns).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    fraud_accounts = set(transactions.loc[transactions["is_fraud"] == 1, "source_account"]).union(
        set(transactions.loc[transactions["is_fraud"] == 1, "destination_account"])
    )
    accounts = pd.DataFrame(account_rows)
    accounts["account_label"] = accounts["account_id"].map(lambda acc: 1 if acc in fraud_accounts else 0)
    accounts.loc[accounts["is_hard_negative"] == 1, "account_label"] = 0
    meta = {
        "seed": seed,
        "preset": "standard",
        "generator": "neurotrace-synthetic-v2",
        "n_transactions": int(len(transactions)),
        "n_accounts": int(len(accounts)),
        "n_fraud_transactions": int((transactions["is_fraud"] == 1).sum()),
        "n_fraud_accounts": int(accounts["account_label"].sum()),
        "n_hard_negatives": int(accounts["is_hard_negative"].sum()),
        "ring_sizes": ring_sizes,
        "label_rule": (
            "A transaction is labeled is_fraud=1 only when this generator plants it "
            "inside a coordinated ring scenario. An account label is 1 when the account "
            "sent or received at least one planted fraud transaction, except legitimate "
            "high-activity merchants and payroll or rent hubs, which stay labeled 0."
        ),
        "limitations": (
            "These labels describe a planted simulation. They are not proof that any "
            "real account committed fraud. Metrics on this dataset do not estimate "
            "production banking accuracy."
        ),
    }
    return SyntheticBundle(transactions=transactions, accounts=accounts, meta=meta)


def transactions_for_model(transactions: pd.DataFrame) -> pd.DataFrame:
    """Drop generator-only columns before graph/feature construction."""
    keep = [
        "transaction_id",
        "timestamp",
        "source_account",
        "destination_account",
        "amount",
        "device_id",
        "beneficiary_id",
        "channel",
    ]
    if "is_fraud" in transactions.columns:
        keep.append("is_fraud")
    return transactions[keep].copy()
