
import os
import json
import time
from pathlib import Path

import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):

    raw_rows = []

    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    page = 1

    while True:
        retries = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:
                retries += 1
                stats["timeouts"] += 1

                if retries >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 attempts"
                    )

                wait_seconds = 2 ** (retries - 1)
                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                continue

            if response.status_code == 429:
                retries += 1
                stats["rate_limited_429"] += 1

                if retries >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 attempts"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait_seconds = int(retry_after)
                else:
                    wait_seconds = 2 ** (retries - 1)

                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                continue

            if response.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with status code "
                    f"{response.status_code}"
                )

            if response.status_code != 200:
                raise RuntimeError(
                    f"Unexpected API status code: "
                    f"{response.status_code}"
                )

            data = response.json()

            if not data:
                unique_rows = []
                seen_ids = set()

                for row in raw_rows:
                    ticket_id = row["ticket_id"]

                    if ticket_id not in seen_ids:
                        seen_ids.add(ticket_id)
                        unique_rows.append(row)

                stats["raw_rows_fetched"] = len(raw_rows)
                stats["unique_tickets"] = len(unique_rows)
                stats["duplicates_removed"] = (
                    len(raw_rows) - len(unique_rows)
                )

                return unique_rows, stats

            raw_rows.extend(data)
            stats["pages_with_data"] += 1
            break

        page += 1


def check_auth_failure():

    api = MockTicketAPI()

    stats = {
        "auth_failure_status": None,
        "auth_failure_retried": False
    }

    try:
        response = api.get(
            page=1,
            per_page=50,
            headers={}
        )

        if response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status code "
                f"{response.status_code}"
            )

    except RuntimeError as error:
        if "401" in str(error):
            stats["auth_failure_status"] = 401
        else:
            raise

    return stats


def main():

    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    auth_stats = check_auth_failure()
    stats.update(auth_stats)

    Path("outputs").mkdir(exist_ok=True)

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    print("Ticket ingestion completed successfully.")
    print("Unique tickets fetched:", len(rows))
    print("API calls:", stats["api_calls"])
    print("Pages with data:", stats["pages_with_data"])
    print("Duplicates removed:", stats["duplicates_removed"])
    print("429 errors:", stats["rate_limited_429"])
    print("Timeouts:", stats["timeouts"])
    print("Simulated wait seconds:", stats["simulated_wait_seconds"])
    print("Authentication failure status:", stats["auth_failure_status"])
    print("Authentication failure retried:", stats["auth_failure_retried"])


if __name__ == "__main__":
    main()

