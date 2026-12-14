
"""Part D: Churn modelling, evaluation, and business decisions.

Run from the repository root:
    python part_d_model.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_validate, cross_val_predict,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def make_logistic(class_weight=None):
    """Create a preprocessing and logistic-regression pipeline."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight=class_weight,
        ),
    )


def load_data():
    """Load data in its existing file order and prepare clean predictors."""
    df = pd.read_csv(INPUT_FILE)

    # Blank ticket counts mean no ticket was recorded.
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    numeric_features = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    categorical_features = ["line", "contract"]

    X = pd.get_dummies(
        df[numeric_features + categorical_features],
        columns=categorical_features,
        drop_first=True,
    ).astype(float)

    y = df["churned"].astype(int)

    if len(df) != 2388 or int(y.sum()) != 331 or X.shape[1] != 12:
        raise ValueError(
            "Input does not match expected assignment data: "
            f"rows={len(df)}, churners={int(y.sum())}, "
            f"features={X.shape[1]}."
        )

    return df, X, y


def split_data(X, y):
    """Create the required stratified train/test split."""
    return train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def run_split_and_baseline(X_train, X_test, y_train, y_test):
    """Save split counts and the predict-no-churn baseline."""
    predictions = np.zeros(len(y_test), dtype=int)

    baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "lazy_recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
    }

    with open(
        OUTPUT_DIR / "split_and_baseline.json", "w", encoding="utf-8"
    ) as file:
        json.dump(baseline, file, indent=4)

    print("\nTASK 1 — Split and baseline")
    print(json.dumps(baseline, indent=4))
    return baseline


def run_leakage_scan(df, y):
    """Scan nine numeric features and two possible leakage columns."""
    candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
        "retention_offer_declined",
        "cancellation_reason",
    ]

    rows = []

    for feature in candidates:
        if feature == "cancellation_reason":
            values = (
                df[feature].notna()
                & df[feature].astype(str).str.strip().ne("")
            ).astype(int)
        else:
            values = pd.to_numeric(df[feature], errors="coerce")
            values = values.fillna(values.median())

        auc = roc_auc_score(y, values)
        direction_free_auc = max(float(auc), float(1 - auc))

        rows.append({
            "feature": feature,
            "single_feature_auc": direction_free_auc,
            "flagged": direction_free_auc >= 0.90,
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "leakage_scan.csv", index=False)

    print("\nTASK 2 — Leakage scan")
    print(result.to_string(index=False))
    return result


def run_leakage_model_comparison(
    df, X, y, train_indices, test_indices
):
    """Compare clean logistic regression with two leakage fields."""
    leakage = pd.DataFrame(index=df.index)

    leakage["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"], errors="coerce"
    )

    leakage["cancellation_reason"] = (
        df["cancellation_reason"].notna()
        & df["cancellation_reason"].astype(str).str.strip().ne("")
    ).astype(int)

    variants = {
        "clean": X,
        "with_leakage": pd.concat([X, leakage], axis=1),
    }

    rows = []

    for name, features in variants.items():
        X_train = features.iloc[train_indices]
        X_test = features.iloc[test_indices]
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        model = make_logistic()
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        coefficients = np.abs(
            model.named_steps["logisticregression"].coef_[0]
        )

        largest_index = int(np.argmax(coefficients))
        other_coefficients = np.delete(
            coefficients, largest_index
        )

        rows.append({
            "variant": name,
            "test_auc": float(
                roc_auc_score(y_test, probabilities)
            ),
            "largest_abs_coefficient": float(
                coefficients[largest_index]
            ),
            "median_abs_other_coefficients": float(
                np.median(other_coefficients)
            ),
        })

    result = pd.DataFrame(rows)
    result.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False,
    )

    print("\nLeakage model comparison")
    print(result.to_string(index=False))
    return result


def build_candidate_models():
    """Return the 16 required candidate classifiers."""
    return {
        "lr": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "knn_k3": KNeighborsClassifier(
            n_neighbors=3, metric="euclidean"
        ),
        "knn_k5": KNeighborsClassifier(
            n_neighbors=5, metric="euclidean"
        ),
        "knn_k7": KNeighborsClassifier(
            n_neighbors=7, metric="euclidean"
        ),
        "knn_k9": KNeighborsClassifier(
            n_neighbors=9, metric="euclidean"
        ),
        "knn_k11": KNeighborsClassifier(
            n_neighbors=11, metric="euclidean"
        ),
        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7, p=1
        ),
        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy", random_state=RANDOM_STATE
        ),
        "dt_gini": DecisionTreeClassifier(
            criterion="gini", random_state=RANDOM_STATE
        ),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
    }


def run_model_comparison(X_train, y_train):
    """Evaluate 16 models with five-fold stratified CV."""
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "f1": "f1",
        "auc": "roc_auc",
        "accuracy": "accuracy",
    }

    rows = []

    for name, estimator in build_candidate_models().items():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            estimator,
        )

        start = time.perf_counter()

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        elapsed = time.perf_counter() - start

        auc_mean = float(np.mean(scores["test_auc"]))
        auc_std = float(np.std(scores["test_auc"], ddof=1))

        rows.append({
            "model": name,
            "cv_f1_mean": float(np.mean(scores["test_f1"])),
            "cv_f1_std": float(np.std(scores["test_f1"], ddof=1)),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": float(
                np.mean(scores["test_accuracy"])
            ),
            "train_accuracy_mean": float(
                np.mean(scores["train_accuracy"])
            ),
            "fit_seconds_mean": float(
                np.mean(scores["fit_time"])
            ),
        })

        print(f"Completed model: {name} ({elapsed:.1f} seconds)")

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\nTASK 3 — Model comparison, sorted by CV AUC")
    print(
        result.sort_values(
            "cv_auc_mean", ascending=False
        ).to_string(index=False)
    )

    return result


def run_imbalance_comparison(X_train, X_test, y_train, y_test):
    """Compare no correction, class weighting, and train-only SMOTE."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        imputer.fit_transform(X_train)
    )
    X_test_scaled = scaler.transform(
        imputer.transform(X_test)
    )

    strategies = []

    plain = LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    )
    plain.fit(X_train_scaled, y_train)
    strategies.append(("none", plain))

    weighted = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    weighted.fit(X_train_scaled, y_train)
    strategies.append(("class_weight_balanced", weighted))

    smote = SMOTE(random_state=RANDOM_STATE)
    X_smote, y_smote = smote.fit_resample(
        X_train_scaled, y_train
    )

    smote_model = LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    )
    smote_model.fit(X_smote, y_smote)
    strategies.append(("smote", smote_model))

    rows = []

    for name, model in strategies:
        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

        rows.append({
            "strategy": name,
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision": float(
                precision_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "f1": float(
                f1_score(y_test, predictions, zero_division=0)
            ),
            "roc_auc": float(
                roc_auc_score(y_test, probabilities)
            ),
        })

    result = pd.DataFrame(rows)
    result.to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False,
    )

    print("\nTASK 4 — Imbalance strategies")
    print(result.to_string(index=False))
    print(
        f"SMOTE training rows: {len(y_smote)}; "
        f"SMOTE training churners: {int(np.sum(y_smote))}"
    )

    return result, int(len(y_smote)), int(np.sum(y_smote))


def calculate_net_value(tp, fp, contact_cost=500):
    """Calculate retention value minus contact costs, in INR."""
    retained_value = tp * 0.35 * 4800
    contact_cost_total = (tp + fp) * contact_cost
    return retained_value - contact_cost_total


def run_threshold_analysis(X_train, X_test, y_train, y_test):
    """Evaluate thresholds and select business-value and F1 optima."""
    model = make_logistic()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    rows = []
    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        actual = y_test.to_numpy()

        tp = int(np.sum((predictions == 1) & (actual == 1)))
        fp = int(np.sum((predictions == 1) & (actual == 0)))
        fn = int(np.sum((predictions == 0) & (actual == 1)))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        rows.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "net_value_inr": calculate_net_value(tp, fp, 500),
        })

    table = pd.DataFrame(rows)
    table.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False,
    )

    # In a tie, choose the lower threshold.
    net_choice = table.sort_values(
        ["net_value_inr", "threshold"],
        ascending=[False, True],
    ).iloc[0]

    f1_choice = table.sort_values(
        ["f1", "threshold"],
        ascending=[False, True],
    ).iloc[0]

    chosen = {
        "threshold": float(net_choice["threshold"]),
        "net_value_inr": float(net_choice["net_value_inr"]),
        "f1_optimal_threshold": float(f1_choice["threshold"]),
        "net_value_at_f1_optimal_inr": float(
            f1_choice["net_value_inr"]
        ),
    }

    with open(
        OUTPUT_DIR / "chosen_threshold.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(chosen, file, indent=4)

    doubled_cost_values = [
        calculate_net_value(int(row["tp"]), int(row["fp"]), 1000)
        for _, row in table.iterrows()
    ]

    best_doubled_index = int(np.argmax(doubled_cost_values))
    best_doubled_threshold = float(
        table.iloc[best_doubled_index]["threshold"]
    )

    print("\nTASK 5 — Threshold analysis")
    print(table.to_string(index=False))
    print("Chosen threshold:")
    print(json.dumps(chosen, indent=4))
    print(
        "Best threshold when contact cost is INR 1,000:",
        best_doubled_threshold,
    )

    return chosen


def run_coefficients_and_oof_scores(
    X_train, y_train, X, y, chosen_threshold
):
    """Save logistic coefficients and out-of-fold churn scores."""
    fitted_model = make_logistic()
    fitted_model.fit(X_train, y_train)

    coefficients = pd.DataFrame({
        "feature": X.columns,
        "coefficient": fitted_model.named_steps[
            "logisticregression"
        ].coef_[0],
    })

    coefficients.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = cross_val_predict(
        make_logistic(),
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    threshold = float(chosen_threshold["threshold"])

    risk_bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(
            oof_probabilities >= threshold / 2,
            "Medium",
            "Low",
        ),
    )

    # Preserve the original CSV row order.
    original_df = pd.read_csv(INPUT_FILE)

    scores = pd.DataFrame({
        "subscriber_id": original_df["subscriber_id"],
        "churn_probability": np.round(oof_probabilities, 4),
        "risk_band": risk_bands,
    })

    scores.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False,
    )

    summary = {
        "oof_roc_auc": float(
            roc_auc_score(y, oof_probabilities)
        ),
        "threshold": threshold,
        "rows_per_band": {},
        "churn_rate_per_band": {},
    }

    for band in ["High", "Medium", "Low"]:
        mask = scores["risk_band"] == band
        summary["rows_per_band"][band] = int(mask.sum())
        summary["churn_rate_per_band"][band] = (
            float(y.loc[mask].mean()) if mask.any() else None
        )

    with open(
        OUTPUT_DIR / "churn_scores_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTASK 6 — Logistic coefficients")
    print(coefficients.to_string(index=False))

    print("\nTASK 6 — OOF churn-score summary")
    print(json.dumps(summary, indent=4))

    return coefficients, scores, summary


def main():
    # Create the Part D input automatically from the Q09 SQL output.
    source_file = OUTPUT_DIR / "sql_q09_features.csv"

    if not source_file.exists():
        raise FileNotFoundError(
            "Q09 output not found. Run python run_queries.py first."
        )

    pd.read_csv(source_file).to_csv(INPUT_FILE, index=False)
    print("Created outputs/subscriber_features.csv automatically.")

    df, X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    # TASK 1
    run_split_and_baseline(
        X_train, X_test, y_train, y_test
    )

    # TASK 2
    run_leakage_scan(df, y)

    train_indices, test_indices = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    run_leakage_model_comparison(
        df, X, y, train_indices, test_indices
    )

    # TASK 3
    run_model_comparison(X_train, y_train)

    # TASK 4
    _, smote_rows, smote_churners = run_imbalance_comparison(
        X_train, X_test, y_train, y_test
    )

    baseline_path = OUTPUT_DIR / "split_and_baseline.json"

    with open(baseline_path, encoding="utf-8") as file:
        baseline = json.load(file)

    baseline["smote_train_rows"] = smote_rows
    baseline["smote_train_churners"] = smote_churners

    with open(
        baseline_path, "w", encoding="utf-8"
    ) as file:
        json.dump(baseline, file, indent=4)

    # TASK 5
    chosen_threshold = run_threshold_analysis(
        X_train, X_test, y_train, y_test
    )

    # TASK 6
    run_coefficients_and_oof_scores(
        X_train, y_train, X, y, chosen_threshold
    )

    print(
        "\nPart D finished. Required output files "
        "were written to outputs/."
    )


if __name__ == "__main__":
    main()
