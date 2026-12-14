"""Part E1: validated ticket extraction and retry experiment."""

import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean" / "tickets.csv"
OUTPUTS = ROOT / "outputs"


def extract_one(ticket_id, message, max_attempts):
    feedback = ""
    prompt_lengths = []
    last_failure = "unknown"

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(message, feedback)
        prompt_lengths.append(len(prompt))

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
            problems = check(result)

            if problems:
                last_failure = "; ".join(problems)
            else:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "result": result,
                    "prompt_chars": sum(prompt_lengths)
                }

        except ValueError as exc:
            last_failure = str(exc)

        feedback = (
            "Your previous response was invalid: "
            + last_failure
            + ". Return corrected JSON only."
        )

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "result": None,
        "prompt_chars": sum(prompt_lengths)
    }


def main():
    OUTPUTS.mkdir(exist_ok=True)

    tickets = pd.read_csv(DATA)
    tickets = tickets.sort_values("ticket_id").head(300).copy()

    tradeoff_rows = []
    final_results = []
    total_before = 0
    total_after = 0

    for _, row in tickets.iterrows():
        original = str(row["text"])
        cleaned = clean_for_prompt(original)
        total_before += len(original)
        total_after += len(cleaned)

    for max_attempts in (1, 2, 3):
        accepted = 0
        rejected = 0
        total_calls = 0
        total_prompt_chars = 0

        for _, row in tickets.iterrows():
            outcome = extract_one(
                str(row["ticket_id"]),
                str(row["text"]),
                max_attempts
            )

            total_calls += outcome["attempts"]
            total_prompt_chars += outcome["prompt_chars"]

            if outcome["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1

            if max_attempts == 2:
                result = outcome["result"] or {}
                final_results.append({
                    "ticket_id": row["ticket_id"],
                    "status": outcome["status"],
                    "attempts": outcome["attempts"],
                    "failure_reason": outcome["failure_reason"],
                    "issue_type": result.get("issue_type", ""),
                    "urgency": result.get("urgency", "")
                })

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": total_calls / len(tickets),
            "prompt_chars": total_prompt_chars
        })

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUTS / "extraction_tradeoff.csv", index=False
    )

    pd.DataFrame(final_results).to_csv(
        OUTPUTS / "extraction_results.csv", index=False
    )

    reduction = (
        (total_before - total_after) / total_before * 100
        if total_before else 0
    )

    with open(OUTPUTS / "prompt_cleaning.json", "w") as f:
        json.dump({
            "chars_before": total_before,
            "chars_after": total_after,
            "reduction_pct": round(reduction, 2)
        }, f, indent=2)

    accepted_rows = pd.read_csv(
        OUTPUTS / "extraction_results.csv"
    )
    accepted_rows = accepted_rows[
        accepted_rows["status"] == "accepted"
    ]

    source = tickets[["ticket_id", "category"]].copy()
    merged = accepted_rows.merge(source, on="ticket_id", how="left")

    def expected_issue(category):
        value = str(category).lower()

        if "billing" in value:
            return "billing"
        if "cancel" in value:
            return "cancellation"
        if any(word in value for word in ("router", "roaming", "sim")):
            return "technical"
        return "other"

    if len(merged):
        agreement = (
            merged["issue_type"]
            == merged["category"].map(expected_issue)
        ).mean()
    else:
        agreement = 0.0

    with open(OUTPUTS / "extraction_quality.json", "w") as f:
        json.dump({
            "accepted": int(len(merged)),
            "issue_type_agreement": round(float(agreement), 4)
        }, f, indent=2)

    print("Part E1 complete.")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("Prompt cleaning:", total_before, "->", total_after)
    print("Issue-type agreement:", round(float(agreement), 4))


if __name__ == "__main__":
    main()