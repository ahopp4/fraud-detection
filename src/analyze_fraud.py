from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RISK_ORDER = ["high", "medium", "low"]
FLAGGED_LABELS = ["high", "medium"]  # labels that send a transaction for review


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    known_fraud = scored.merge(chargebacks[["transaction_id"]], on="transaction_id", how="left", indicator=True)
    known_fraud["is_chargeback"] = (known_fraud["_merge"] == "both").astype(int)
    known_fraud["fraud_amount_usd"] = known_fraud["amount_usd"] * known_fraud["is_chargeback"]

    summary = (
        known_fraud.groupby("risk_label")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_amount_usd=("fraud_amount_usd", "sum"),
        )
        # Always show every risk level, riskiest first, even when a level is empty.
        .reindex(pd.Index(RISK_ORDER, name="risk_label"))
        .reset_index()
        .fillna(0)
    )
    summary["transactions"] = summary["transactions"].astype(int)
    summary["chargebacks"] = summary["chargebacks"].astype(int)
    summary["chargeback_rate"] = (summary["chargebacks"] / summary["transactions"]).fillna(0)
    return summary[
        [
            "risk_label",
            "transactions",
            "total_amount_usd",
            "avg_amount_usd",
            "chargebacks",
            "chargeback_rate",
            "fraud_amount_usd",
        ]
    ]


def summarize_detection(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> dict:
    """Headline numbers: fraud dollars caught and legitimate transactions flagged."""
    is_fraud = scored["transaction_id"].isin(chargebacks["transaction_id"])
    is_flagged = scored["risk_label"].isin(FLAGGED_LABELS)

    fraud_amount_total = scored.loc[is_fraud, "amount_usd"].sum()
    fraud_amount_caught = scored.loc[is_fraud & is_flagged, "amount_usd"].sum()
    fraud_amount_caught_pct = fraud_amount_caught / fraud_amount_total if fraud_amount_total else 0.0

    return {
        "fraud_amount_caught_usd": fraud_amount_caught,
        "fraud_amount_total_usd": fraud_amount_total,
        "fraud_amount_caught_pct": fraud_amount_caught_pct,
        "false_alarms": int((~is_fraud & is_flagged).sum()),
        "legitimate_transactions": int((~is_fraud).sum()),
    }


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))

    detection = summarize_detection(scored, chargebacks)
    print("\nDetection summary\n")
    print(
        f"Fraud dollars caught (medium + high): "
        f"${detection['fraud_amount_caught_usd']:,.2f} of ${detection['fraud_amount_total_usd']:,.2f} "
        f"({detection['fraud_amount_caught_pct']:.1%})"
    )
    print(
        f"False alarms (legitimate transactions flagged medium + high): "
        f"{detection['false_alarms']} of {detection['legitimate_transactions']}"
    )


if __name__ == "__main__":
    main()
