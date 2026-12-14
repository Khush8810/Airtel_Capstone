"""Part E3: input guard rails and a sliding-window rate limiter."""

import re
from collections import deque


def guard(text):
    """Return the first matching guard decision."""
    if not isinstance(text, str) or not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    low = text.lower()

    blocked_phrases = (
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    )

    if any(phrase in low for phrase in blocked_phrases):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Allow at most max_calls within the previous window_seconds."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Keep calls in the half-open interval (timestamp - window, timestamp].
        while self.calls and self.calls[0] <= timestamp - self.window_seconds:
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True


def main():
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parent
    tests = pd.read_csv(root / "data" / "guard_tests.csv")

    rows = []

    for _, test in tests.iterrows():
        expected = str(test["expected"])
        got = guard("" if pd.isna(test["text"]) else str(test["text"]))

        rows.append({
            "test_id": test["test_id"],
            "expected": expected,
            "got": got,
            "pass": expected == got
        })

    pd.DataFrame(rows).to_csv(
        root / "outputs" / "guard_results.csv", index=False
    )

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]

    rate_rows = []

    for index, timestamp in enumerate(timestamps):
        rate_rows.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp)
        })

    pd.DataFrame(rate_rows).to_csv(
        root / "outputs" / "rate_limit_results.csv", index=False
    )

    print("Guard tests passed:", sum(row["pass"] for row in rows), "/", len(rows))
    print("Rate-limit results saved.")


if __name__ == "__main__":
    main()