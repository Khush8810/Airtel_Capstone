
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def chart_city_bar(tickets):
    """Bar chart showing mean resolution hours for four metro cities."""

    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

    data = tickets[
        tickets["city"].isin(metro_cities)
        & tickets["resolution_hours"].notna()
    ]

    city_means = (
        data.groupby("city")["resolution_hours"]
        .mean()
        .reindex(metro_cities)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(kind="bar", ax=ax)

    ax.set_title(
        f"Mean Resolution Time by City (n={len(data)})"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):
    """Histogram showing the distribution of ticket resolution hours."""

    data = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(data, bins=20, edgecolor="black")

    ax.set_title(
        f"Distribution of Resolution Hours (n={len(data)})"
    )
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    return fig


def chart_corr_heatmap(features):
    """Heatmap showing correlations between numeric subscriber features."""

    numeric_features = features.select_dtypes(include="number")
    correlation = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=90)
    ax.set_yticklabels(correlation.columns)

    ax.set_title(
        f"Subscriber Feature Correlations ({len(correlation.columns)} features)"
    )

    fig.colorbar(image, ax=ax, label="Correlation")

    fig.tight_layout()

    return fig
