
"""Part A: Clean subscriber, ticket and monthly usage data."""

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


DATA = Path("data")
CLEAN = DATA / "clean"
OUTPUTS = Path("outputs")


def missing(series):
    return (
        series.astype(str).str.strip()
        .str.lower()
        .isin(["", "na", "null", "none", "nan"])
    )


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(subscribers, plans):
    df = subscribers.copy()

    exact = int(df.duplicated().sum())
    after_exact = df.drop_duplicates(keep="first")
    key_duplicates = int(
        after_exact.duplicated(subset=["subscriber_id"]).sum()
    )

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(
        df["monthly_charges_inr"], errors="coerce"
    )
    billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    dates = pd.to_datetime(df["signup_date"], errors="coerce")

    known_plans = set(plans["plan_id"].astype(str).str.strip())
    plan_ids = df["plan_id"].astype(str).str.strip()

    valid = (
        tenure.between(1, 72)
        & charges.gt(0)
        & billed.notna()
    )

    results = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", int(missing(df["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(missing(df["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(missing(df["support_calls_30d"]).sum())),
        ("missing_plan_id", int(missing(df["plan_id"]).sum())),
        ("contract_distinct_raw", int(df["contract"].nunique(dropna=False))),
        ("city_distinct_raw", int(df["city"].nunique(dropna=False))),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & charges.le(0)).sum())),
        ("billing_total_mismatch", int((valid & ((billed - tenure * charges).abs() > 0.01)).sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int((~missing(df["plan_id"]) & ~plan_ids.isin(known_plans)).sum())),
    ]

    OUTPUTS.mkdir(exist_ok=True)

    pd.DataFrame(
        results, columns=["check", "value"]
    ).to_csv(OUTPUTS / "audit_report.csv", index=False)


def clean_subscribers(raw, plans):
    df = raw.copy()
    rejected = []
    stats = {}

    # Normalize text before duplicate detection.
    for col in df.select_dtypes(include="object").columns:
        df[col] = (
            df[col].astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        if col != "cancellation_reason":
            df.loc[
                df[col].str.lower().isin(
                    ["", "na", "null", "none", "nan"]
                ),
                col
            ] = pd.NA

    if "name" in df:
        df["name"] = df["name"].str.title()

    if "phone" in df:
        df["phone"] = (
            df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
        )

    if "contract" in df:
        df["contract"] = (
            df["contract"].str.lower().str.replace(" ", "-", regex=False)
        )
        df["contract"] = df["contract"].replace(
            {"mnth-to-month": "month-to-month"}
        )

    if "city" in df:
        df["city"] = df["city"].str.title()

    # First remove exact duplicate rows.
    # The helper column must be added AFTER this step.
    before = len(df)
    df = df.drop_duplicates(keep="first").copy()
    stats["exact_duplicates_dropped"] = before - len(df)

    # Then retain the latest record for each subscriber.
    df["_file_order"] = range(len(df))

    before = len(df)
    df["_last_updated"] = pd.to_datetime(
        df["last_updated"], errors="coerce"
    )

    df = df.sort_values(
        ["_last_updated", "_file_order"],
        kind="stable"
    )

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    ).copy()

    stats["stale_key_duplicates_dropped"] = before - len(df)

    df = (
        df.sort_values("_file_order", kind="stable")
        .drop(columns=["_file_order", "_last_updated"])
    )

    known = set(plans["plan_id"].astype(str).str.strip())

    missing_plan = df["plan_id"].isna()

    unknown_plan = (
        ~missing_plan
        & ~df["plan_id"].astype(str).str.strip().isin(known)
    )

    for _, row in df.loc[missing_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df.loc[unknown_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    stats["rejected_subscribers"] = int(
        (missing_plan | unknown_plan).sum()
    )

    df = df.loc[~(missing_plan | unknown_plan)].copy()

    eligible = df.copy()

    eligible["monthly_charges_inr"] = pd.to_numeric(
        eligible["monthly_charges_inr"],
        errors="coerce"
    )

    eligible = eligible[
        eligible["monthly_charges_inr"].gt(0)
    ].sort_values("subscriber_id")

    eligible_ids = eligible["subscriber_id"].astype(str).tolist()

    for col in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = pd.NA

    df.loc[
        df["monthly_charges_inr"].le(0),
        "monthly_charges_inr"
    ] = pd.NA

    df["tenure_months_imputed"] = df["tenure_months"].isna()

    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
    )

    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    df["tenure_months"] = df["tenure_months"].fillna(
        df["tenure_months"].median()
    )

    df["support_calls_30d"] = df["support_calls_30d"].fillna(
        df["support_calls_30d"].median()
    )

    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(
            df["monthly_charges_inr"].median()
        )
    )

    stats["imputed_tenure_months"] = int(
        df["tenure_months_imputed"].sum()
    )

    stats["imputed_monthly_charges_inr"] = int(
        df["monthly_charges_inr_imputed"].sum()
    )

    stats["imputed_support_calls_30d"] = int(
        df["support_calls_30d_imputed"].sum()
    )

    parsed = pd.to_datetime(df["signup_date"], errors="coerce")

    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d")

    df.loc[df["signup_date_invalid"], "signup_date"] = ""

    stats["signup_date_invalid_flagged"] = int(
        df["signup_date_invalid"].sum()
    )

    billed = pd.to_numeric(
        df["total_billed_inr"], errors="coerce"
    )

    # Compare only rows where original tenure and charges were valid.
    expected = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    df["billing_mismatch"] = (
        billed.notna()
        & ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & ((billed - expected).abs() > 0.01)
    )

    stats["billing_mismatch_flagged"] = int(
        df["billing_mismatch"].sum()
    )

    columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df["tenure_months"] = (
        df["tenure_months"].round().astype(int)
    )

    df["support_calls_30d"] = (
        df["support_calls_30d"].round().astype(int)
    )

    for col in ["retention_offer_declined", "churned"]:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .fillna(0)
            .astype(int)
        )

    df["cancellation_reason"] = (
        df["cancellation_reason"].fillna("")
    )

    df = (
        df[columns]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    stats["subscribers_out"] = len(df)

    return df, rejected, stats, eligible_ids


def fetch_tickets():
    api = MockTicketAPI(path="data/ticket_store.json")

    rows, api_stats = fetch_all(
        api,
        sleep=lambda seconds: None
    )

    return pd.DataFrame(rows), api_stats


def clean_tickets(tickets, valid_ids):
    tickets = tickets.copy()

    orphan = ~tickets["subscriber_id"].astype(str).isin(valid_ids)

    rejected = [
        {
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        }
        for _, row in tickets.loc[orphan].iterrows()
    ]

    clean = tickets.loc[~orphan].copy()

    if "created_at" in clean.columns:
        parsed_created = pd.to_datetime(
            clean["created_at"], errors="coerce"
        )

        clean["created_at"] = (
            parsed_created.dt.strftime("%Y-%m-%dT%H:%M:%S")
            .fillna("")
        )

    if "resolution_hours" in clean.columns:
        clean["resolution_hours"] = (
            clean["resolution_hours"].fillna("")
        )

    if "ticket_id" in clean.columns:
        clean = clean.sort_values("ticket_id")

    return clean.reset_index(drop=True), rejected


def clean_usage(usage, valid_ids):
    usage = usage.copy()

    orphan = ~usage["subscriber_id"].astype(str).isin(valid_ids)

    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f'{row["subscriber_id"]}|{row["month"]}',
            "reason": "orphan_subscriber"
        }
        for _, row in usage.loc[orphan].iterrows()
    ]

    return (
        usage.loc[~orphan].reset_index(drop=True),
        rejected
    )


def run_cleaning_pass(raw, plans, usage):
    subscribers, rejected_subs, stats, eligible_ids = (
        clean_subscribers(raw, plans)
    )

    tickets, api_stats = fetch_tickets()

    valid_ids = set(
        subscribers["subscriber_id"].astype(str)
    )

    clean_ticket, rejected_ticket = clean_tickets(
        tickets, valid_ids
    )

    clean_usage_df, rejected_usage = clean_usage(
        usage, valid_ids
    )

    CLEAN.mkdir(parents=True, exist_ok=True)

    subscribers.to_csv(
        CLEAN / "subscribers.csv",
        index=False
    )

    clean_ticket.to_csv(
        CLEAN / "tickets.csv",
        index=False
    )

    clean_usage_df.to_csv(
        CLEAN / "monthly_usage.csv",
        index=False
    )

    rejected = (
        rejected_subs
        + rejected_ticket
        + rejected_usage
    )

    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    ).to_csv(
        OUTPUTS / "rejected_rows.csv",
        index=False
    )

    stats.update({
        "tickets_out": len(clean_ticket),
        "usage_rows_out": len(clean_usage_df),
        "rejected_tickets": len(rejected_ticket),
        "rejected_usage_rows": len(rejected_usage)
    })

    return stats, api_stats, eligible_ids


def run_imputation_experiment(raw, eligible_ids):
    eligible = raw.copy()

    eligible["subscriber_id"] = (
        eligible["subscriber_id"].astype(str)
    )

    eligible = eligible[
        eligible["subscriber_id"].isin(set(eligible_ids))
    ]

    eligible = (
        eligible.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    eligible["monthly_charges_inr"] = pd.to_numeric(
        eligible["monthly_charges_inr"],
        errors="coerce"
    )

    eligible = eligible[
        eligible["monthly_charges_inr"].gt(0)
    ].reset_index(drop=True)

    if len(eligible) < 200:
        raise ValueError(
            "Fewer than 200 eligible rows for Task 7."
        )

    hidden = random.Random(7).sample(
        range(len(eligible)),
        200
    )

    truth = eligible.loc[
        hidden,
        "monthly_charges_inr"
    ].astype(float).reset_index(drop=True)

    observed = eligible["monthly_charges_inr"].copy()
    observed.loc[hidden] = pd.NA

    mean_value = observed.mean()
    median_value = observed.median()

    plan_medians = (
        eligible.assign(observed_charge=observed)
        .groupby("plan_id")["observed_charge"]
        .median()
    )

    predictions = {
        "global_mean": [mean_value] * 200,
        "global_median": [median_value] * 200,
        "plan_median": (
            eligible.loc[hidden, "plan_id"]
            .map(plan_medians)
            .fillna(median_value)
            .tolist()
        )
    }

    results = []

    for strategy, values in predictions.items():
        mae = (
            truth - pd.Series(values)
        ).abs().mean()

        results.append({
            "strategy": strategy,
            "mae_inr": round(float(mae), 2)
        })

    pd.DataFrame(
        results,
        columns=["strategy", "mae_inr"]
    ).to_csv(
        OUTPUTS / "imputation_experiment.csv",
        index=False
    )

    return results


def main():
    OUTPUTS.mkdir(exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(
        DATA / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    usage = pd.read_csv(
        DATA / "monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    run_audit(raw, plans)

    stats1, api_stats, eligible_ids = run_cleaning_pass(
        raw, plans, usage
    )

    hash1 = sha256_file(
        CLEAN / "subscribers.csv"
    )

    stats2, _, eligible_ids2 = run_cleaning_pass(
        raw, plans, usage
    )

    hash2 = sha256_file(
        CLEAN / "subscribers.csv"
    )

    clean_log = {
        key: stats2[key]
        for key in [
            "exact_duplicates_dropped",
            "stale_key_duplicates_dropped",
            "rejected_subscribers",
            "imputed_tenure_months",
            "imputed_monthly_charges_inr",
            "imputed_support_calls_30d",
            "billing_mismatch_flagged",
            "signup_date_invalid_flagged",
            "subscribers_out",
            "tickets_out",
            "usage_rows_out",
            "rejected_tickets",
            "rejected_usage_rows"
        ]
    }

    clean_log["sha256_run1"] = hash1
    clean_log["sha256_run2"] = hash2

    with open(
        OUTPUTS / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(clean_log, f, indent=4)

    experiment = run_imputation_experiment(
        raw, eligible_ids2
    )

    print("\nPART A CLEANING COMPLETED")
    print("-------------------------")
    print("Subscribers:", stats2["subscribers_out"])
    print("Tickets:", stats2["tickets_out"])
    print("Monthly usage:", stats2["usage_rows_out"])
    print("Rejected tickets:", stats2["rejected_tickets"])
    print("Rejected usage:", stats2["rejected_usage_rows"])
    print("Repeatability:", hash1 == hash2)

    print("\nTASK 7: IMPUTATION EXPERIMENT")

    for result in experiment:
        print(
            result["strategy"],
            "MAE:",
            result["mae_inr"],
            "INR"
        )

    print("\nAll required output files have been generated.")


if __name__ == "__main__":
    main()
