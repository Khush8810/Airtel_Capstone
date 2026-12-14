
"""Independently reconcile SQLite results with pandas and DuckDB.

SQLite rounds half away from zero, while pandas rounds half to even.
For q08, subscriber S1861 can differ by exactly 0.01; floating-point
representation can make this appear as 0.010000000000001563.

The comparison therefore uses an absolute tolerance of 0.01 + 1e-9
and zero relative tolerance.

Run from the repository root:
    python part_b_reconcile.py
"""

import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


os.makedirs("outputs", exist_ok=True)

DB_PATH = "data/care.db"
QUERY_PATH = "queries.sql"
TOLERANCE = 0.01 + 1e-9


def read_named_queries(path):
    """Read named SQL queries from queries.sql."""
    with open(path, encoding="utf-8") as file:
        text = file.read()

    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)

    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def compare_frames(sql_df, other_df):
    """Compare two DataFrames, allowing small numeric differences."""
    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    for column in sql_df.columns:
        left = sql_df[column].reset_index(drop=True)
        right = other_df[column].reset_index(drop=True)

        left_numeric = pd.to_numeric(left, errors="coerce")
        right_numeric = pd.to_numeric(right, errors="coerce")

        numeric_column = (
            pd.api.types.is_numeric_dtype(left)
            or pd.api.types.is_numeric_dtype(right)
        )

        if numeric_column:
            if not np.all(
                np.isclose(
                    left_numeric.to_numpy(dtype=float),
                    right_numeric.to_numpy(dtype=float),
                    atol=TOLERANCE,
                    rtol=0,
                    equal_nan=True,
                )
            ):
                return False
        else:
            if not left.fillna("").astype(str).equals(
                right.fillna("").astype(str)
            ):
                return False

    return True


def pandas_q02(subscribers):
    """Recalculate plan summaries using pandas."""
    result = (
        subscribers.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean"),
        )
        .reset_index()
    )

    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = (
        result["churn_rate_pct"] * 100
    ).round(2)

    return result[
        ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]
    ].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subscribers):
    """Recalculate the plan LEFT JOIN summary using pandas."""
    result = plans.merge(
        subscribers.groupby("plan_id")
        .size()
        .rename("subscribers")
        .reset_index(),
        on="plan_id",
        how="left",
    )

    result["subscribers"] = result["subscribers"].fillna(0).astype(int)

    return result[
        ["plan_id", "plan_name", "subscribers"]
    ].sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    """Recalculate the four set-operation counts using pandas."""
    categories = tickets["category"].str.lower()

    billing = set(
        tickets.loc[categories == "billing", "subscriber_id"].dropna()
    )
    router = set(
        tickets.loc[categories == "router", "subscriber_id"].dropna()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    """Recalculate the top three subscribers in each city."""
    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    )

    grouped = df.groupby("city", sort=False)["monthly_charges_inr"]

    df["row_num"] = grouped.rank(method="first", ascending=False).astype(int)
    df["rnk"] = grouped.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = (
        grouped.rank(method="dense", ascending=False).astype(int)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    df = df[df["row_num"] <= 3]

    return df[
        [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr",
        ]
    ].sort_values(
        ["city", "row_num"]
    ).reset_index(drop=True)


def pandas_q08(usage):
    """Recalculate monthly usage trends using pandas."""
    df = usage.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    grouped = df.groupby("subscriber_id", sort=False)

    df["usage_sep_gb"] = grouped["data_gb"].shift(1)

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda series: series.rolling(
                window=3, min_periods=1
            ).mean()
        )
    )

    df["usage_change_pct"] = (
        (df["data_gb"] - df["usage_sep_gb"])
        * 100
        / df["usage_sep_gb"].replace(0, np.nan)
    )

    october = df[df["month"] == "2026-10"].copy()

    october["usage_oct_gb"] = october["data_gb"]

    for column in [
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]:
        october[column] = october[column].round(2)

    return october[
        [
            "subscriber_id", "usage_oct_gb", "usage_sep_gb",
            "usage_change_pct", "usage_3m_avg_gb",
        ]
    ].sort_values("subscriber_id").reset_index(drop=True)


def elapsed_seconds(function):
    """Measure how long a calculation takes."""
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    return result, seconds


def main():
    queries = read_named_queries(QUERY_PATH)

    required_queries = [
        "q01_filter",
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]

    for name in required_queries:
        if name not in queries:
            raise ValueError(f"Missing query: {name}")

    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    duck_connection = duckdb.connect()

    try:
        plans = pd.read_csv("data/plans.csv")
        subscribers = pd.read_csv("data/clean/subscribers.csv")
        tickets = pd.read_csv("data/clean/tickets.csv")
        usage = pd.read_csv("data/clean/monthly_usage.csv")

        # Read SQLite query results.
        sql_results = {}

        for name in required_queries:
            sql_results[name] = pd.read_sql_query(
                queries[name], connection
            )

        # Independently calculate five results using pandas.
        pandas_results = {
            "q02_plan_summary": pandas_q02(subscribers),
            "q03_plan_leftjoin": pandas_q03(plans, subscribers),
            "q05_set_operations": pandas_q05(tickets),
            "q07_top_per_city": pandas_q07(subscribers),
            "q08_usage_trend": pandas_q08(usage),
        }

        reconciliation = []

        for name, other_df in pandas_results.items():
            match = compare_frames(sql_results[name], other_df)

            reconciliation.append({
                "query": name,
                "engine": "pandas",
                "rows_sql": len(sql_results[name]),
                "rows_other": len(other_df),
                "match": match,
            })

            print(f"{name} vs pandas: {match}")

        # Recalculate q07 using DuckDB.
        duck_connection.register("subscribers", subscribers)

        duck_q07 = duck_connection.execute(
            queries["q07_top_per_city"]
        ).df()

        match = compare_frames(
            sql_results["q07_top_per_city"], duck_q07
        )

        reconciliation.append({
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_results["q07_top_per_city"]),
            "rows_other": len(duck_q07),
            "match": match,
        })

        print(f"q07_top_per_city vs DuckDB: {match}")

        pd.DataFrame(reconciliation).to_csv(
            "outputs/sql_pandas_reconciliation.csv",
            index=False,
        )

        # Run q01 without pagination and record its row count.
        q01_unpaged = re.sub(
            r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
            "",
            queries["q01_filter"],
            flags=re.I,
        )

        unpaged_result = pd.read_sql_query(
            q01_unpaged, connection
        )

        with open(
            "outputs/q01_unpaged_rows.txt", "w", encoding="utf-8"
        ) as file:
            file.write(str(len(unpaged_result)) + "\n")

        print("q01 rows without LIMIT/OFFSET:", len(unpaged_result))

        # Measure SQLite, pandas and DuckDB for q07 and q08.
        engine_results = []

        for name in ["q07_top_per_city", "q08_usage_trend"]:
            # SQLite timing.
            _, seconds = elapsed_seconds(
                lambda: pd.read_sql_query(queries[name], connection)
            )

            engine_results.append({
                "engine": "sqlite",
                "query": name,
                "seconds": seconds,
            })

            # pandas timing.
            pandas_function = (
                pandas_q07 if name == "q07_top_per_city"
                else pandas_q08
            )
            pandas_input = (
                subscribers if name == "q07_top_per_city"
                else usage
            )

            _, seconds = elapsed_seconds(
                lambda: pandas_function(pandas_input)
            )

            engine_results.append({
                "engine": "pandas",
                "query": name,
                "seconds": seconds,
            })

            # DuckDB timing.
            if name == "q07_top_per_city":
                duck_connection.register("subscribers", subscribers)
            else:
                duck_connection.register("monthly_usage", usage)

            _, seconds = elapsed_seconds(
                lambda: duck_connection.execute(
                    queries[name]
                ).df()
            )

            engine_results.append({
                "engine": "duckdb",
                "query": name,
                "seconds": seconds,
            })

        pd.DataFrame(engine_results).to_csv(
            "outputs/engine_comparison.csv",
            index=False,
        )

        print("\nReconciliation results:")
        print(pd.DataFrame(reconciliation).to_string(index=False))

        print("\nEngine comparison:")
        print(pd.DataFrame(engine_results).to_string(index=False))

        if not all(row["match"] for row in reconciliation):
            print("\nWARNING: At least one reconciliation did not match.")
        else:
            print("\nAll reconciliation comparisons passed.")

    finally:
        connection.close()
        duck_connection.close()


if __name__ == "__main__":
    main()
