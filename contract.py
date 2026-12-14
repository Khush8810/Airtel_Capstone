"""Shared contract for structured ticket extraction."""

import json

CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]}
}


def clean_for_prompt(text):
    """Remove exclamation marks and normalise whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build a prompt using the shared contract."""
    parts = [
        "You are a telecom customer-support ticket extraction assistant.",
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT, indent=2)
    ]

    if feedback:
        parts.append(feedback)

    parts.append("MESSAGE: " + clean_for_prompt(text))
    return "\n".join(parts)


def parse(raw):
    """Parse strict JSON. Do not repair malformed responses."""
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    return result


def check(result):
    """Return a list of contract violations."""
    problems = []

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("Missing key: " + key)
            continue

        value = result[key]
        expected = rule["type"]

        if expected == "string":
            valid = isinstance(value, str)
        elif expected == "boolean":
            valid = isinstance(value, bool)
        elif expected == "number":
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            )
        elif isinstance(expected, list):
            valid = (
                (value is None and "null" in expected)
                or (isinstance(value, str) and "string" in expected)
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and "number" in expected
                )
            )
        else:
            valid = False

        if not valid:
            problems.append(
                "Wrong type for " + key + ": expected " + str(expected)
            )
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(
                "Invalid value for " + key + ": " + str(value)
            )

    return problems