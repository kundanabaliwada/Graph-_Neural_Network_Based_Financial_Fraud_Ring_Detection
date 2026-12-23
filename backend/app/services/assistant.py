"""Investigation assistant. Live answers come from stored runs, not hardcoded account facts."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque

from app.db import AlertRecord, AssistantMessage, DatasetRecord, RunRecord, utcnow
from app.services.detection import load_run_result
from app.services.llm import LLMError, assistant_status, generate_answer, remember_llm_failure, remember_llm_success
from app.services.store import load_transactions, new_id
from app.config import settings

KNOWLEDGE = {
    "what is neurotrace": "NeuroTrace scores accounts from payment graphs and helps a reviewer inspect connected groups. It does not block payments or decide guilt.",
    "what neurotrace does": "NeuroTrace scores accounts from payment graphs and helps a reviewer inspect rings. It does not block payments or decide guilt.",
    "what does neurotrace do": "NeuroTrace scores accounts from payment graphs and helps a reviewer inspect rings. It does not block payments or decide guilt.",
    "graphsage": "GraphSAGE builds an account representation by aggregating messages from transfer and shared-device neighbors. The score is an account-level risk estimate.",
    "random forest": "The Random Forest baseline uses the same account features as GraphSAGE and does not pass messages across the graph.",
    "graphsage vs random forest": "GraphSAGE can use neighbor messages from the payment graph. Random Forest scores each account from its own features. Compare them with the held-out precision, recall, F1, and PR-AUC stored on the latest run.",
    "fraud detection methodology": "NeuroTrace builds account features from transfers, then scores accounts with GraphSAGE and a Random Forest baseline. The operating threshold is chosen on validation data. Test labels are not used to choose it.",
    "risk score": "A risk score is the model output for an account. Scores are compared with configurable hold and block thresholds to recommend ALLOW, HOLD, or BLOCK.",
    "limitations": "Demo labels are simulated. Metrics are not banking accuracy. A person must review every lead. The assistant cannot confirm or dismiss a case.",
    "model limitations": "Demo labels are simulated. Metrics are not banking accuracy. A person must review every lead. The assistant cannot confirm or dismiss a case.",
    "decision engine": "ALLOW, HOLD, and BLOCK are review recommendations from account scores. HOLD means the transfer needs manual investigation. None of these sentences authorizes or stops a payment.",
    "fraud ring": "A connected group of flagged accounts is a community. Shared devices, beneficiaries, repeated transfers, and cycles can raise a ring risk score. Connectivity alone is not a confirmed fraud ring.",
    "fraud ring identification": "NeuroTrace groups flagged accounts that are connected by transfers. Shared devices, shared beneficiaries, and money leaving the group are review evidence. The group is a lead, not a confirmed fraud ring.",
    "graph neural": "A graph neural network updates each account from its neighbors. NeuroTrace uses GraphSAGE on transfer and shared-device edges.",
    "neighbor aggregation": "Neighbor aggregation combines messages from connected accounts so the score can reflect the surrounding payment pattern.",
    "false positive": "A false positive is a legitimate account that the model flags. A false negative is a labeled fraud account that the model misses.",
    "false negative": "A false negative is a labeled fraud account that the model misses. A false positive is a legitimate account that the model flags.",
    "precision": "Precision is the share of flagged accounts that are labeled positive in the evaluation split. Recall is the share of labeled positives that were flagged. F1 balances the two. PR-AUC summarizes precision and recall across thresholds.",
    "recall": "Recall is the share of labeled positive accounts that the model flagged. Precision is the share of flagged accounts that are labeled positive.",
    "pr-auc": "PR-AUC summarizes precision and recall across thresholds on the evaluation split. It is not a live payment-block rate.",
    "f1": "F1 is the harmonic mean of precision and recall on the evaluation split.",
    "threshold": "The operating threshold is selected on validation F1. Test labels are not used to choose it. Scores at or above that threshold are flagged for review.",
    "detection threshold": "The operating threshold is selected on validation F1. HOLD starts at the configured hold threshold, and BLOCK starts at the operating threshold.",
    "suspicious accounts": "Suspicious accounts are accounts whose stored score is at or above the operating threshold. That flag is a review lead, not a finding of guilt.",
    "transaction patterns": "Transaction review uses stored transfers and the higher of the two account scores. The recommendation is not a transaction-level model prediction.",
    "shared devices": "A shared device is a device id used by more than one source account in the stored transfers. Shared use is evidence for review, not proof of a fraud ring.",
    "beneficiar": "A beneficiary is the stored beneficiary id on a transfer. Several source accounts paying the same beneficiary can be review evidence.",
    "investigation workflow": "A reviewer opens an alert or ring case, reads the stored evidence, and may confirm, dismiss, or leave the case open. Those actions record a review. They do not move money.",
    "fraud alerts": "An alert is created when an account score meets the operating threshold on a detection run. Open alerts are still waiting for review.",
}

SUGGESTIONS = [
    "What does NeuroTrace do?",
    "Summarize the latest detection run.",
    "How many fraud alerts are pending?",
    "Compare GraphSAGE and Random Forest.",
    "Explain precision and recall.",
]

_hits: dict[str, deque] = defaultdict(deque)


def rate_limited(client: str, limit: int = 30, window: int = 60) -> bool:
    now = time.time()
    bucket = _hits[client]
    while bucket and now - bucket[0] > window:
        bucket.popleft()
    if len(bucket) >= limit:
        return True
    bucket.append(now)
    return False


def _latest_run(session) -> RunRecord | None:
    return session.query(RunRecord).filter(RunRecord.status == "succeeded").order_by(RunRecord.created_at.desc()).first()


def _run_summary(session, run: RunRecord) -> list[str]:
    result = load_run_result(run)
    alerts = session.query(AlertRecord).filter(AlertRecord.run_id == run.id).all()
    open_alerts = [row for row in alerts if row.status == "open"]
    facts = [
        f"Latest successful run {run.id} used {run.model_name} with operating threshold {run.threshold:.2f}.",
        f"The latest run has {len(alerts)} alerts, and {len(open_alerts)} are still open.",
        f"{len(result.get('flagged_accounts') or [])} accounts are at or above the operating threshold.",
        f"{len(result.get('rings') or [])} connected groups are stored for this run.",
    ]
    comparison = result.get("comparison")
    if comparison:
        for name in ("graphsage", "baseline"):
            test = comparison[name]["test"]
            facts.append(
                f"{name} held-out precision {test['precision']}, recall {test['recall']}, "
                f"F1 {test['f1']}, PR-AUC {test['pr_auc']}, ROC-AUC {test.get('roc_auc')}."
            )
    else:
        facts.append("This run scored with a saved model, so precision and recall are not reported.")
    return facts


def _facts(session, message: str) -> tuple[str, list[str]]:
    text = message.lower()
    run = _latest_run(session)
    facts: list[str] = []
    if run is None:
        return "No successful detection run is stored yet.", facts

    result = load_run_result(run)
    alerts = session.query(AlertRecord).filter(AlertRecord.run_id == run.id).all()
    account_match = re.search(r"\b(ACC-[A-Z0-9]+)\b", message, flags=re.IGNORECASE)
    if account_match is None and re.search(r"\baccount\b", text):
        bare = re.search(r"\baccount\s+([A-Z0-9-]+)\b", message, flags=re.IGNORECASE)
        if bare:
            candidate = bare.group(1).upper()
            known = [row["account_id"] for row in result["scores"]]
            exact = next((item for item in known if item == candidate or item.endswith(candidate)), None)
            if exact:
                account_match = type("Match", (), {"group": lambda self, _n=1: exact})()
            else:
                facts.append(
                    f"No account named {candidate} is in the latest run. Demo account ids look like ACC-F101, not plain numbers."
                )
                return "account", facts
    ring_match = re.search(r"\b(RING-\d+)\b", message, flags=re.IGNORECASE)

    if account_match:
        account_id = account_match.group(1).upper()
        score = next((row for row in result["scores"] if row["account_id"] == account_id), None)
        evidence = next((item for item in result["evidence"] if item["account_id"] == account_id), None)
        alert = next((row for row in alerts if row.account_id == account_id), None)
        if score is None:
            facts.append(f"Account {account_id} is not in the latest run.")
        else:
            key = "graphsage_score" if run.model_name == "graphsage" else "baseline_score"
            facts.append(f"Account {account_id} has score {float(score[key] or 0):.3f} on run {run.id}.")
            if alert:
                facts.append(f"Alert {alert.id} is {alert.status}.")
            if evidence:
                facts.extend(evidence.get("reason_summaries") or [])
                related = evidence.get("related_accounts") or []
                facts.append("Related accounts: " + (", ".join(related[:8]) or "none recorded") + ".")
                devices = evidence.get("shared_devices") or []
                if devices:
                    facts.append("Shared devices: " + ", ".join(str(item.get("device_id", item)) for item in devices[:6]) + ".")
                beneficiaries = evidence.get("beneficiaries") or []
                if beneficiaries:
                    facts.append("Beneficiaries: " + ", ".join(str(item) for item in beneficiaries[:6]) + ".")
                if evidence.get("ring_id"):
                    facts.append(f"Stored ring id: {evidence['ring_id']}.")
        return "account", facts

    if ring_match:
        ring_id = ring_match.group(1).upper()
        ring = next((item for item in result.get("rings") or [] if item["ring_id"] == ring_id), None)
        if ring is None:
            facts.append(f"{ring_id} is not in the latest run.")
        else:
            facts.append(
                f"{ring_id} has {ring['size']} accounts, classification {ring.get('classification', 'connected_community')}, "
                f"and ring risk {ring.get('risk_score', 'unscored')}."
            )
            facts.append("Accounts: " + ", ".join(ring["accounts"]))
            facts.append(ring.get("finding") or "This group is an investigative lead.")
        return "ring", facts

    if "shared device" in text or "shared devices" in text or "beneficiar" in text:
        dataset = session.get(DatasetRecord, run.dataset_id)
        transactions = load_transactions(dataset)
        if "beneficiar" in text:
            counts = transactions.groupby("beneficiary_id")["source_account"].nunique().sort_values(ascending=False)
            shared = [(str(name), int(count)) for name, count in counts.items() if int(count) > 1][:5]
            if shared:
                facts.append(
                    "Beneficiaries used by more than one source account: "
                    + ", ".join(f"{name} ({count} accounts)" for name, count in shared)
                    + "."
                )
            else:
                facts.append("No beneficiary in the latest run is shared by more than one source account.")
        else:
            device_users = transactions.groupby("device_id")["source_account"].nunique().sort_values(ascending=False)
            shared = [(str(name), int(count)) for name, count in device_users.items() if int(count) > 1][:5]
            if shared:
                facts.append(
                    "Devices used by more than one source account: "
                    + ", ".join(f"{name} ({count} accounts)" for name, count in shared)
                    + "."
                )
            else:
                facts.append("No device in the latest run is shared by more than one source account.")
        return "patterns", facts

    if "pending" in text or "how many" in text and "alert" in text:
        open_alerts = [row for row in alerts if row.status == "open"]
        facts.append(f"The latest run has {len(alerts)} alerts, and {len(open_alerts)} are still open.")
        return "alerts", facts
    if "highest" in text or "suspicious accounts" in text:
        key = "graphsage_score" if run.model_name == "graphsage" else "baseline_score"
        ranked = sorted(result["scores"], key=lambda row: float(row[key] or 0), reverse=True)
        if ranked:
            facts.append(f"The highest score on the latest run is {ranked[0]['account_id']} at {float(ranked[0][key] or 0):.3f}.")
        facts.append(f"{len(result.get('flagged_accounts') or [])} accounts are at or above the operating threshold.")
        flagged = list(result.get("flagged_accounts") or [])[:8]
        if flagged:
            facts.append("Flagged accounts: " + ", ".join(str(item) for item in flagged) + ".")
        return "scores", facts
    if "compare" in text or "random forest" in text or "confusion" in text or "latest" in text or "precision" in text or "recall" in text or "pr-auc" in text or "threshold" in text:
        facts.extend(_run_summary(session, run))
        return "evaluation", facts
    return "general", facts


def _knowledge_answer(message: str) -> str | None:
    text = message.lower()
    ranked = sorted(KNOWLEDGE.items(), key=lambda item: len(item[0]), reverse=True)
    for key, answer in ranked:
        if key in text or all(part in text for part in key.split()[:2]):
            return answer
    if "dashboard" in text or "overview" in text:
        return "Overview shows live account, transaction, alert, and held-out metric counts from the latest successful run. Empty values mean no run has finished yet."
    if "detection page" in text or "fraud detection" in text:
        return "Fraud Detection trains on labeled data or scores a file with a saved run. BLOCK, HOLD, and ALLOW are review recommendations."
    return None


def _fallback_text(facts: list[str], knowledge: str | None) -> tuple[str, str]:
    if facts:
        text = "Retrieved facts:\n- " + "\n- ".join(facts)
        text += "\n\nInterpretation: these records are investigative leads, not confirmation of criminal activity."
        return "retrieved", text
    if knowledge:
        return "knowledge", knowledge
    return (
        "fallback",
        "I can explain NeuroTrace, summarize the latest run, or look up an account or ring id from stored results.",
    )


def answer(session, message: str) -> dict:
    cleaned = message.strip()
    if not cleaned:
        raise ValueError("Message is required.")
    if len(cleaned) > 2000:
        raise ValueError("Message is too long.")
    kind, facts = _facts(session, cleaned)
    knowledge = _knowledge_answer(cleaned)
    notes = [KNOWLEDGE["limitations"]]
    if knowledge and knowledge not in notes:
        notes.append(knowledge)
    run = _latest_run(session)
    context = list(facts)
    if run is not None and kind == "general":
        context = _run_summary(session, run)
    elif run is not None and facts:
        summary = _run_summary(session, run)
        for item in summary:
            if item not in context:
                context.append(item)

    warning = None
    source, text = _fallback_text(facts, knowledge)
    mode = "knowledge"
    if settings.llm_key_configured:
        try:
            text = generate_answer(cleaned, context, notes)
            source = "llm"
            mode = "llm"
            remember_llm_success()
        except LLMError as exc:
            remember_llm_failure(exc)
            warning = exc.message
            mode = "unavailable"
            source, text = _fallback_text(facts, knowledge)
            text += f"\n\nThe language model did not answer: {exc.message} This reply uses stored NeuroTrace results."

    created = utcnow()
    session.add(AssistantMessage(id=new_id("msg"), role="user", content=cleaned, created_at=created))
    session.add(AssistantMessage(id=new_id("msg"), role="assistant", content=text, created_at=created))
    session.commit()
    status = assistant_status()
    return {
        "answer": text,
        "source": source,
        "mode": mode if source == "llm" or warning else status["mode"],
        "facts": facts,
        "kind": kind,
        "warning": warning,
        "created_at": created,
        "disclaimer": "NeuroTrace AI does not confirm fraud, close cases, or authorize payments.",
    }
