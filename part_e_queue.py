"""Part E5: compare urgency-only and churn-risk-aware ticket queues."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean"
OUTPUTS = ROOT / "outputs"


def churn_rate(queue, subscriber_features):
    """Calculate churn rate among distinct subscribers in a queue."""
    distinct = queue[["subscriber_id"]].drop_duplicates()

    joined = distinct.merge(
        subscriber_features[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="left"
    )

    if joined.empty:
        return 0.0

    return float(joined["churned"].mean())


def main():
    extraction = pd.read_csv(OUTPUTS / "extraction_results.csv")
    extraction = extraction[extraction["status"] == "accepted"].copy()

    tickets = pd.read_csv(DATA / "tickets.csv")
    churn_scores = pd.read_csv(OUTPUTS / "churn_scores.csv")
    subscriber_features = pd.read_csv(
        OUTPUTS / "subscriber_features.csv"
    )

    # Join extracted ticket details to the original ticket timestamps.
    work = extraction.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="inner"
    )

    # Attach Part D risk scores.
    work = work.merge(
        churn_scores[
            ["subscriber_id", "churn_probability", "risk_band"]
        ],
        on="subscriber_id",
        how="left"
    )

    work["urgency_order"] = work["urgency"].map({
        "urgent": 0,
        "normal": 1,
        "low": 2
    })

    work["risk_order"] = work["risk_band"].map({
        "High": 0,
        "Medium": 1,
        "Low": 2
    })

    if work["risk_band"].isna().any():
        raise ValueError("Some tickets do not have a Part D risk score.")

    # Queue A: urgency first, then oldest ticket.
    urgency_only = work.sort_values(
        ["urgency_order", "created_at", "ticket_id"],
        ascending=[True, True, True],
        kind="stable"
    ).head(25).copy()

    # Queue B: urgency first, then churn risk, then oldest ticket.
    risk_aware = work.sort_values(
        ["urgency_order", "risk_order", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
        kind="stable"
    ).head(25).copy()

    # Save the risk-aware queue.
    priority_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_aware[priority_columns].to_csv(
        OUTPUTS / "priority_queue.csv", index=False
    )

    base_rate = float(subscriber_features["churned"].mean())
    urgency_rate = churn_rate(urgency_only, subscriber_features)
    risk_rate = churn_rate(risk_aware, subscriber_features)

    urgency_subscribers = int(
        urgency_only["subscriber_id"].nunique()
    )
    risk_subscribers = int(
        risk_aware["subscriber_id"].nunique()
    )

    lift = risk_rate / base_rate if base_rate else 0.0

    metrics = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": urgency_subscribers,
        "urgency_only_churn_rate": round(urgency_rate, 4),
        "risk_aware_distinct_subscribers": risk_subscribers,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(lift, 2),
        "urgency_only_low_band_tickets": int(
            (urgency_only["risk_band"] == "Low").sum()
        )
    }

    with open(OUTPUTS / "queue_evaluation.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Part E5 complete.")
    print(json.dumps(metrics, indent=2))
    print("\nFirst five tickets in the risk-aware queue:")
    print(risk_aware[priority_columns].head().to_string(index=False))


if __name__ == "__main__":
    main()