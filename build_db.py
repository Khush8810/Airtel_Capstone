
"""Build the SQLite database from the cleaned CSV files.

Run from the repository root:
    python build_db.py
"""

import os
import sqlite3

import pandas as pd


DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def clean_value(value):
    """Convert pandas values into values SQLite can store."""
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    return value


def get_unique_phone(connection):
    """Find a phone number not already used in subscribers."""
    candidate = "9999999999"

    while connection.execute(
        "SELECT 1 FROM subscribers WHERE phone = ?", (candidate,)
    ).fetchone():
        candidate = str(int(candidate) - 1).zfill(10)

    return candidate


def load_table(connection, csv_path, table_name, columns):
    """Load a CSV into an existing SQLite table."""
    df = pd.read_csv(csv_path)

    for column in columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column '{column}' in {csv_path}"
            )

    rows = []
    for record in df[columns].to_dict(orient="records"):
        # Store Yes/No autopay values as 1/0.
        if "autopay" in record:
            value = str(record["autopay"]).strip().lower()
            if value in ("yes", "true", "1"):
                record["autopay"] = 1
            elif value in ("no", "false", "0"):
                record["autopay"] = 0

        rows.append(tuple(clean_value(v) for v in record.values()))

    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)

    connection.executemany(
        f"INSERT INTO {table_name} ({column_names}) "
        f"VALUES ({placeholders})",
        rows,
    )

    return len(rows)


def run_constraint_tests(connection):
    """Test database constraints and roll back every test insert."""
    tests = []

    subscriber = connection.execute(
        "SELECT subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, support_calls_30d, "
        "autopay, signup_date, cancellation_reason, "
        "retention_offer_declined, churned "
        "FROM subscribers LIMIT 1"
    ).fetchone()

    subscriber_columns = [
        "subscriber_id", "name", "phone", "city", "plan_id",
        "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined", "churned",
    ]

    def try_insert(test_name, sql, values, default_check=False):
        raised = False
        message = ""

        try:
            connection.execute(sql, values)

            if default_check:
                result = connection.execute(
                    "SELECT country, support_calls_30d "
                    "FROM subscribers WHERE subscriber_id = ?",
                    (values[0],),
                ).fetchone()
                message = (
                    f"country={result[0]};"
                    f"support_calls_30d={result[1]}"
                )

        except sqlite3.IntegrityError as error:
            raised = True
            message = str(error)

        finally:
            connection.rollback()

        tests.append({
            "test": test_name,
            "raised": raised,
            "message": message,
        })

    def subscriber_insert(values):
        placeholders = ", ".join(["?"] * len(subscriber_columns))
        columns = ", ".join(subscriber_columns)
        return (
            f"INSERT INTO subscribers ({columns}) "
            f"VALUES ({placeholders})"
        )

    # Test 1: Foreign key rejects an unknown plan.
    values = list(subscriber)
    values[0] = "TEST_FK_PLAN"
    values[2] = get_unique_phone(connection)
    values[4] = "P99"
    try_insert(
        "fk_unknown_plan",
        subscriber_insert(values),
        values,
    )

    # Test 2: Primary key rejects a duplicate subscriber ID.
    values = list(subscriber)
    values[2] = get_unique_phone(connection)
    try_insert(
        "pk_duplicate",
        subscriber_insert(values),
        values,
    )

    # Test 3: Unique constraint rejects a reused phone number.
    values = list(subscriber)
    values[0] = "TEST_UNIQUE_PHONE"
    try_insert(
        "unique_phone",
        subscriber_insert(values),
        values,
    )

    # Test 4: NOT NULL rejects a missing subscriber name.
    values = list(subscriber)
    values[0] = "TEST_NULL_NAME"
    values[1] = None
    values[2] = get_unique_phone(connection)
    try_insert(
        "not_null_name",
        subscriber_insert(values),
        values,
    )

    # Test 5: Foreign key rejects a ticket for an unknown subscriber.
    ticket = connection.execute(
        "SELECT ticket_id, subscriber_id, created_at, category, "
        "channel, priority, city, agent_id, resolution_hours, text "
        "FROM tickets LIMIT 1"
    ).fetchone()

    ticket_columns = [
        "ticket_id", "subscriber_id", "created_at", "category",
        "channel", "priority", "city", "agent_id",
        "resolution_hours", "text",
    ]

    ticket_values = list(ticket)
    ticket_values[0] = "TEST_FK_SUBSCRIBER"
    ticket_values[1] = "S9999"

    placeholders = ", ".join(["?"] * len(ticket_columns))
    columns = ", ".join(ticket_columns)

    try_insert(
        "fk_unknown_subscriber",
        f"INSERT INTO tickets ({columns}) VALUES ({placeholders})",
        ticket_values,
    )

    # Test 6: Omitted columns should receive their DEFAULT values.
    values = list(subscriber)
    values[0] = "TEST_DEFAULTS"
    values[2] = get_unique_phone(connection)

    default_columns = [
        column for column in subscriber_columns
        if column not in ("support_calls_30d",)
    ]
    default_values = [
        values[subscriber_columns.index(column)]
        for column in default_columns
    ]

    placeholders = ", ".join(["?"] * len(default_columns))
    columns = ", ".join(default_columns)

    try_insert(
        "defaults",
        f"INSERT INTO subscribers ({columns}) "
        f"VALUES ({placeholders})",
        default_values,
        default_check=True,
    )

    return pd.DataFrame(tests)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    if not os.path.exists(SCHEMA_PATH):
        raise FileNotFoundError(f"Could not find {SCHEMA_PATH}")

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    connection = sqlite3.connect(DB_PATH)

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        with open(SCHEMA_PATH, encoding="utf-8") as file:
            connection.executescript(file.read())

        # Load the five tables.
        load_table(
            connection, "data/plans.csv", "plans",
            ["plan_id", "plan_name", "line",
             "monthly_price_inr", "data_cap_gb"],
        )

        load_table(
            connection, "data/agents.csv", "agents",
            ["agent_id", "agent_name", "city",
             "hours_before", "hours_after"],
        )

        load_table(
            connection, "data/clean/subscribers.csv", "subscribers",
            ["subscriber_id", "name", "phone", "city", "plan_id",
             "contract", "tenure_months", "monthly_charges_inr",
             "support_calls_30d", "autopay", "signup_date",
             "cancellation_reason", "retention_offer_declined",
             "churned"],
        )

        load_table(
            connection, "data/clean/tickets.csv", "tickets",
            ["ticket_id", "subscriber_id", "created_at", "category",
             "channel", "priority", "city", "agent_id",
             "resolution_hours", "text"],
        )

        load_table(
            connection, "data/clean/monthly_usage.csv", "monthly_usage",
            ["subscriber_id", "month", "data_gb"],
        )

        connection.commit()

        # Record table row counts.
        table_names = [
            "plans", "subscribers", "agents", "tickets", "monthly_usage"
        ]

        counts = []
        for table in table_names:
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            counts.append({"table": table, "rows": count})

        pd.DataFrame(counts).to_csv(
            "outputs/db_counts.csv", index=False
        )

        # Test constraints. Every test insert is rolled back.
        constraint_results = run_constraint_tests(connection)
        constraint_results.to_csv(
            "outputs/constraint_tests.csv", index=False
        )

        print("Database created successfully.")
        print(pd.DataFrame(counts).to_string(index=False))
        print("\nConstraint tests:")
        print(constraint_results.to_string(index=False))

    finally:
        connection.close()


if __name__ == "__main__":
    main()
