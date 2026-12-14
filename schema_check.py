
# Schema validation for Airtel subscriber records

import pandas as pd
from pathlib import Path
from collections import Counter


# 1. Define the exact schema from the capstone instructions.
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},

    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04",
                    "P05", "P06", "P07", "P08"]
    },

    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },

    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },

    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },

    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },

    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


# 2. Safely convert a value into an integer.
def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


# 3. Safely convert a value into a float.
def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


# 4. Validate one subscriber record.
def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():

        value = str(record.get(field, "")).strip()

        # Check whether the value is missing.
        if value in ["", "NA", "null", "None"]:
            if rules["required"]:
                violations.append((field, "required"))

            # Stop checking this field if it is missing.
            continue

        # Check the expected data type.
        if rules["type"] == "int":
            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        elif rules["type"] == "float":
            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        else:
            converted_value = value

        # Check minimum value.
        if "min" in rules:
            if converted_value < rules["min"]:
                violations.append((field, "min"))

        # Check maximum value.
        if "max" in rules:
            if converted_value > rules["max"]:
                violations.append((field, "max"))

        # Check allowed values.
        if "allowed" in rules:
            if converted_value not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations


# 5. Validate every record in one dataset.
def validate_dataset(dataframe):

    violation_counts = Counter()
    rows_with_violations = 0

    for record in dataframe.to_dict(orient="records"):

        record_violations = validate_record(record, SCHEMA)

        if record_violations:
            rows_with_violations += 1

        for field, rule in record_violations:
            violation_counts[(field, rule)] += 1

    return violation_counts, rows_with_violations


# 6. Validate raw and cleaned subscriber data.
def main():

    raw_path = "data/raw_subscribers.csv"
    clean_path = "data/clean/subscribers.csv"

    # Read both files as text to preserve original values.
    raw_data = pd.read_csv(
        raw_path,
        dtype=str,
        keep_default_na=False
    )

    clean_data = pd.read_csv(
        clean_path,
        dtype=str,
        keep_default_na=False
    )

    # Validate both datasets.
    raw_counts, raw_rows_with_violations = validate_dataset(raw_data)

    clean_counts, clean_rows_with_violations = validate_dataset(clean_data)

    # 7. Prepare the report.
    report_rows = []

    for stage, counts, rows_with_violations in [
        ("raw", raw_counts, raw_rows_with_violations),
        ("clean", clean_counts, clean_rows_with_violations)
    ]:

        # Add each field-rule violation count.
        for (field, rule), count in counts.items():

            report_rows.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count
            })

        # Add the total number of rows with any violation.
        report_rows.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violations
        })

    # 8. Create the report with the exact required columns.
    validation_report = pd.DataFrame(
        report_rows,
        columns=["stage", "field", "rule", "violations"]
    )

    # 9. Create outputs folder if it does not exist.
    Path("outputs").mkdir(exist_ok=True)

    # 10. Save the validation report.
    validation_report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print("Schema validation completed successfully!")
    print("Raw subscriber rows:", len(raw_data))
    print("Clean subscriber rows:", len(clean_data))
    print()
    print(validation_report)


if __name__ == "__main__":
    main()
