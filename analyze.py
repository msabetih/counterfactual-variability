import pandas as pd

from itertools import combinations
from counterfactuals import MUTABLE


def compare(a, b, experiment, name_a, name_b):

    merged = a.merge(
        b,
        on="applicant_id",
        suffixes=("_a", "_b")
    )

    # Only compare explanations when both exist
    valid = merged.loc[
        merged["found_a"] & merged["found_b"]
    ]

    n = len(valid)

    feature_diff = 0
    value_diff = 0

    for _, row in valid.iterrows():

        deltas_a = [
            row[f"delta_{f}_a"] for f in MUTABLE
        ]

        deltas_b = [
            row[f"delta_{f}_b"] for f in MUTABLE
        ]

        features_a = [
            delta != 0 for delta in deltas_a
        ]

        features_b = [
            delta != 0 for delta in deltas_b
        ]

        if features_a != features_b:
            feature_diff += 1

        if deltas_a != deltas_b:
            value_diff += 1

    total = len(merged)

    return {
        "experiment": experiment,
        "method_a": name_a,
        "method_b": name_b,
        "total_applicants": total,
        "both_found": n,

        "coverage_disagreement_pct": (
            100 * (
                merged["found_a"] != merged["found_b"]
            ).mean()
            if total else None
        ),

        "feature_disagreement_pct": (
            100 * feature_diff / n if n else None
        ),

        "counterfactual_disagreement_pct": (
            100 * value_diff / n if n else None
        )
    }


def main():

    df = pd.read_csv("results/counterfactuals.csv")

    results = []

    # EXPERIMENT 1:
    # Compare models using MAD normalization

    baseline = df[df["normalization"] == "mad"]

    for a, b in combinations(
        baseline["model"].unique(), 2
    ):

        results.append(compare(
            baseline[baseline["model"] == a],
            baseline[baseline["model"] == b],
            "model_variability",
            a,
            b
        ))

    # EXPERIMENT 2:
    # Compare normalization methods within each model

    for model in df["model"].unique():

        subset = df[df["model"] == model]

        methods = subset["normalization"].unique()

        for a, b in combinations(methods, 2):

            results.append(compare(
                subset[subset["normalization"] == a],
                subset[subset["normalization"] == b],
                "normalization_variability",
                f"{model} - {a}",
                f"{model} - {b}"
            ))

    summary = pd.DataFrame(results)

    summary.to_csv(
        "results/variability_summary.csv",
        index=False
    )

    coverage = (
        df.groupby(["model", "normalization"])["found"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    coverage["coverage_pct"] = (
        coverage["mean"] * 100
    )

    coverage.to_csv(
        "results/coverage.csv",
        index=False
    )

    print(summary.to_string(index=False))
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()