import pandas as pd

from analyze_fraud import summarize_detection, summarize_results


def make_scored():
    # Two fraud transactions ($300 caught in high, $100 missed in low)
    # and three legitimate ones (one wrongly flagged medium).
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount_usd": [300.0, 100.0, 500.0, 20.0, 80.0],
            "risk_label": ["high", "low", "medium", "low", "low"],
        }
    )


def make_chargebacks():
    return pd.DataFrame({"transaction_id": [1, 2]})


def test_summary_shows_all_levels_riskiest_first():
    scored = make_scored()
    summary = summarize_results(scored[scored["risk_label"] != "medium"], make_chargebacks())
    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    medium = summary.set_index("risk_label").loc["medium"]
    assert medium["transactions"] == 0
    assert medium["fraud_amount_usd"] == 0
    assert medium["chargeback_rate"] == 0


def test_summary_reports_fraud_dollars_by_level():
    summary = summarize_results(make_scored(), make_chargebacks()).set_index("risk_label")
    assert summary.loc["high", "fraud_amount_usd"] == 300.0
    assert summary.loc["medium", "fraud_amount_usd"] == 0.0
    assert summary.loc["low", "fraud_amount_usd"] == 100.0
    assert summary.loc["low", "chargebacks"] == 1
    assert summary.loc["low", "transactions"] == 3


def test_detection_summary_dollars_caught_and_false_alarms():
    detection = summarize_detection(make_scored(), make_chargebacks())
    assert detection["fraud_amount_total_usd"] == 400.0
    assert detection["fraud_amount_caught_usd"] == 300.0
    assert detection["fraud_amount_caught_pct"] == 0.75
    assert detection["false_alarms"] == 1
    assert detection["legitimate_transactions"] == 3


def test_detection_summary_with_no_fraud():
    detection = summarize_detection(make_scored(), pd.DataFrame({"transaction_id": []}))
    assert detection["fraud_amount_total_usd"] == 0
    assert detection["fraud_amount_caught_pct"] == 0.0
