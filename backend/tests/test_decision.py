from app.ml.decision import ALLOW_MESSAGE, BLOCK_MESSAGE, decision_from_label, decision_from_score, transaction_decision


def test_score_at_or_above_threshold_blocks():
    verdict = decision_from_score(0.95, 0.95)
    assert verdict["decision"] == "BLOCK"
    assert verdict["fraud_detected"] is True
    assert verdict["message"] == BLOCK_MESSAGE
    assert BLOCK_MESSAGE == "Fraud detected. BLOCK."


def test_score_below_threshold_allows_a_clear_transaction():
    verdict = decision_from_score(0.2, 0.5)
    assert verdict["decision"] == "ALLOWED"
    assert verdict["fraud_detected"] is False
    assert verdict["message"] == ALLOW_MESSAGE
    assert ALLOW_MESSAGE == "ALLOWED. The transaction is clear."


def test_transaction_blocks_when_either_account_is_flagged():
    verdict = transaction_decision(0.1, 0.91, 0.5)
    assert verdict["message"] == BLOCK_MESSAGE
    clear = transaction_decision(0.1, 0.2, 0.5)
    assert clear["message"] == ALLOW_MESSAGE


def test_mid_score_is_held_for_review():
    verdict = decision_from_score(0.55, 0.90, 0.40)
    assert verdict["decision"] == "HOLD"
    assert verdict["fraud_detected"] is False
    assert "manual investigation" in verdict["message"]
    assert "not a payment authorization" in verdict["recommendation_note"]


def test_label_zero_is_allowed_and_label_one_is_blocked():
    assert decision_from_label(1)["message"] == BLOCK_MESSAGE
    assert decision_from_label(0)["message"] == ALLOW_MESSAGE
    assert decision_from_label(None)["decision"] == "UNLABELED"
