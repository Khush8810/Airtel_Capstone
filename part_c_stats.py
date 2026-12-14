
"""Part C: Statistical evidence for ticket resolution times."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats


DATA_FILE = Path("data/clean/tickets.csv")
AGENT_FILE = Path("data/agents.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def calculate_city_tvd(sample, population):
    sample_shares = sample["city"].value_counts(normalize=True)
    population_shares = population["city"].value_counts(normalize=True)

    all_cities = sample_shares.index.union(population_shares.index)

    sample_shares = sample_shares.reindex(all_cities, fill_value=0)
    population_shares = population_shares.reindex(all_cities, fill_value=0)

    return 0.5 * (sample_shares - population_shares).abs().sum()


def main():
    tickets = pd.read_csv(DATA_FILE)
    closed = tickets.dropna(subset=["resolution_hours"]).copy()
    values = closed["resolution_hours"].astype(float)

    # -------------------------------------------------
    # TASK 1: DESCRIPTIVE STATISTICS AND OUTLIERS
    # -------------------------------------------------

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    descriptives = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]

    descriptives_df = pd.DataFrame(
        descriptives, columns=["metric", "value"]
    )
    descriptives_df.to_csv(OUTPUT_DIR / "descriptives.csv", index=False)

    outlier_results = []

    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr
        count = int((values > upper_fence).sum())
        outlier_results.append(("IQR", multiplier, count))

    population_std = values.std(ddof=0)
    z_scores = (values - values.mean()) / population_std
    z_count = int((z_scores.abs() > 3).sum())
    outlier_results.append(("z-score", 3, z_count))

    outliers_df = pd.DataFrame(
        outlier_results,
        columns=["method", "parameter", "count"]
    )
    outliers_df.to_csv(OUTPUT_DIR / "outliers.csv", index=False)

    # -------------------------------------------------
    # TASK 2: SAMPLING METHODS
    # -------------------------------------------------

    population_mean = values.mean()
    sample_size = 400

    srs = closed.sample(n=sample_size, random_state=7)

    stratified = closed.groupby(
        "city", group_keys=False
    ).sample(
        frac=sample_size / len(closed),
        random_state=7
    )

    convenience = closed.sort_values(
        ["city", "ticket_id"]
    ).head(sample_size)

    sampling_results = []

    for method, sample in [
        ("SRS", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        mean_error = abs(
            sample["resolution_hours"].mean() - population_mean
        )
        city_tvd = calculate_city_tvd(sample, closed)

        sampling_results.append(
            (method, len(sample), mean_error, city_tvd)
        )

    sampling_df = pd.DataFrame(
        sampling_results,
        columns=["method", "n", "mean_error", "city_tvd"]
    )
    sampling_df.to_csv(OUTPUT_DIR / "sampling.csv", index=False)

    # -------------------------------------------------
    # TASK 2: CENTRAL LIMIT THEOREM
    # -------------------------------------------------

    rng = np.random.default_rng(42)
    sample_means = []

    for _ in range(500):
        selected = rng.choice(
            values.to_numpy(), size=50, replace=True
        )
        sample_means.append(selected.mean())

    sample_means = np.array(sample_means)

    theoretical_se = values.std(ddof=0) / np.sqrt(50)
    empirical_sd = sample_means.std(ddof=1)

    clt_results = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(values.skew()),
    }

    with open(OUTPUT_DIR / "clt.json", "w") as file:
        json.dump(clt_results, file, indent=4)

    # -------------------------------------------------
    # TASK 3: FIVE HYPOTHESIS TESTS
    # -------------------------------------------------

    test_results = []

    def add_test(test_id, description, statistic, df, p_value):
        decision = (
            "reject_H0" if p_value < 0.05
            else "fail_to_reject_H0"
        )
        test_results.append(
            (test_id, description, statistic, df, p_value, decision)
        )

    # T1: One-sample t-test

    n = len(values)
    mean_value = values.mean()
    sample_std = values.std(ddof=1)

    t1_stat = (mean_value - 24) / (sample_std / np.sqrt(n))
    t1_df = n - 1
    t1_p = 2 * stats.t.sf(abs(t1_stat), df=t1_df)

    add_test(
        "T1",
        "One-sample t-test: mean resolution time versus 24 hours",
        t1_stat, t1_df, t1_p
    )

    # T2: Independent two-sample t-test

    closed["created_at"] = pd.to_datetime(closed["created_at"])
    weekday_mask = closed["created_at"].dt.day_of_week < 5

    weekday = closed.loc[weekday_mask, "resolution_hours"].astype(float)
    weekend = closed.loc[~weekday_mask, "resolution_hours"].astype(float)

    n1, n2 = len(weekday), len(weekend)
    s1, s2 = weekday.std(ddof=1), weekend.std(ddof=1)

    t2_stat = (
        (weekday.mean() - weekend.mean())
        / np.sqrt(s1**2 / n1 + s2**2 / n2)
    )
    t2_df = n1 + n2 - 2
    t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

    add_test(
        "T2",
        "Independent t-test: weekday versus weekend",
        t2_stat, t2_df, t2_p
    )

    # T3: Paired t-test

    agents = pd.read_csv(AGENT_FILE)

    differences = (
        agents["hours_before"].astype(float)
        - agents["hours_after"].astype(float)
    )

    t3_n = len(differences)
    t3_stat = differences.mean() / (
        differences.std(ddof=1) / np.sqrt(t3_n)
    )
    t3_df = t3_n - 1
    t3_p = 2 * stats.t.sf(abs(t3_stat), df=t3_df)

    add_test(
        "T3",
        "Paired t-test: agent hours before versus after",
        t3_stat, t3_df, t3_p
    )

    # T4: One-way ANOVA

    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

    city_groups = [
        closed.loc[
            closed["city"] == city, "resolution_hours"
        ].astype(float).to_numpy()
        for city in metro_cities
    ]

    f_stat, t4_p = stats.f_oneway(*city_groups)

    add_test(
        "T4",
        "One-way ANOVA: resolution time across four metro cities",
        f_stat, len(metro_cities) - 1, t4_p
    )

    # T5: Chi-square test

    metro_tickets = closed[closed["city"].isin(metro_cities)]

    contingency_table = pd.crosstab(
        metro_tickets["city"], metro_tickets["channel"]
    )

    chi_stat, t5_p, t5_df, expected = stats.chi2_contingency(
        contingency_table
    )

    add_test(
        "T5",
        "Chi-square test: city and support channel independence",
        chi_stat, t5_df, t5_p
    )

    hypothesis_df = pd.DataFrame(
        test_results,
        columns=[
            "test_id", "description", "statistic",
            "df", "p_value", "decision"
        ]
    )
    hypothesis_df.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv", index=False
    )

    # -------------------------------------------------
    # TASK 4: CONFIDENCE INTERVALS
    # -------------------------------------------------

    confidence_results = []

    for city in ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]:
        city_values = closed.loc[
            closed["city"] == city, "resolution_hours"
        ].astype(float)

        city_n = len(city_values)
        city_mean = city_values.mean()
        city_std = city_values.std(ddof=1)

        critical_value = stats.t.ppf(0.975, df=city_n - 1)
        margin = critical_value * city_std / np.sqrt(city_n)

        confidence_results.append(
            (
                city,
                city_n,
                city_mean,
                city_mean - margin,
                city_mean + margin
            )
        )

    confidence_df = pd.DataFrame(
        confidence_results,
        columns=["city", "n", "mean", "ci_low", "ci_high"]
    )

    confidence_df.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv", index=False
    )

    # -------------------------------------------------
    # TASK 4: TYPE I ERROR AND POWER SIMULATION
    # -------------------------------------------------

    error_scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]

    error_results = []

    for true_mean, study_size in error_scenarios:
        # Shift population so its mean equals the scenario's true mean
        shifted_values = (
            values.to_numpy() - values.mean() + true_mean
        )

        # A fresh random generator for each scenario
        rng = np.random.default_rng(11)

        # Two-sided critical value at alpha = 0.05
        critical_value = stats.t.ppf(
            0.975, df=study_size - 1
        )

        rejection_count = 0

        for _ in range(2000):
            study = rng.choice(
                shifted_values,
                size=study_size,
                replace=True
            )

            sample_mean = study.mean()
            sample_std = study.std(ddof=1)

            t_stat = (
                (sample_mean - 24)
                / (sample_std / np.sqrt(study_size))
            )

            if abs(t_stat) > critical_value:
                rejection_count += 1

        rejection_rate = rejection_count / 2000

        error_results.append(
            (true_mean, study_size, rejection_rate)
        )

    error_df = pd.DataFrame(
        error_results,
        columns=["true_mean", "sample_size", "rejection_rate"]
    )

    error_df.to_csv(
        OUTPUT_DIR / "error_rates.csv", index=False
    )

    # -------------------------------------------------
    # DISPLAY RESULTS
    # -------------------------------------------------

    print("Part C, Tasks 1, 2, 3 and 4 completed.")

    print("\nDescriptive statistics:")
    print(descriptives_df.to_string(index=False))

    print("\nOutlier results:")
    print(outliers_df.to_string(index=False))

    print("\nSampling comparison:")
    print(sampling_df.to_string(index=False))

    print("\nCLT results:")
    print(json.dumps(clt_results, indent=4))

    print("\nHypothesis test results:")
    print(hypothesis_df.to_string(index=False))

    print("\nConfidence intervals:")
    print(confidence_df.to_string(index=False))

    print("\nError rates:")
    print(error_df.to_string(index=False))


if __name__ == "__main__":
    main()
