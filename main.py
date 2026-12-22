import pandas as pd
from pathlib import Path

from data import load_data, SEED
from models import train_models

from counterfactuals import (
    MUTABLE,
    calculate_scales,
    create_feature_grid,
    generate_candidates,
    find_counterfactuals
)

MAX_APPLICANTS = 150


def main():

    Path("results").mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()

    models = train_models(
        X_train, X_test, y_train, y_test
    )

    if len(models) < 2:
        print(
            "Warning: fewer than two comparable models. "
            "Only normalization variability can be tested."
        )

    # Find applicants rejected by every model
    predictions = pd.DataFrame({
        name: model.predict(X_test)
        for name, model in models.items()
    }, index=X_test.index)

    rejected = X_test.loc[
        (predictions == 0).all(axis=1)
    ]

    print("Common rejected applicants:", len(rejected))

    if rejected.empty:
        raise ValueError("No commonly rejected applicants.")

    # Use a reproducible sample
    applicants = rejected.sample(
        n=min(MAX_APPLICANTS, len(rejected)),
        random_state=SEED
    )

    scales = calculate_scales(X_train)
    grids = create_feature_grid(X_train)

    results = []

    for applicant_id, applicant in applicants.iterrows():

        print("Processing applicant:", applicant_id)

        candidates = generate_candidates(
            applicant, grids
        )

        for model_name, model in models.items():

            explanations = find_counterfactuals(
                model,
                applicant,
                candidates,
                scales
            )

            for method in scales:

                result = explanations.get(method)

                row = {
                    "applicant_id": applicant_id,
                    "model": model_name,
                    "normalization": method,
                    "found": result is not None,
                    "candidate_count": len(candidates),
                    "distance": (
                        result["distance"]
                        if result is not None else None
                    )
                }

                changed_features = []

                for feature in MUTABLE:

                    original = applicant[feature]

                    new = (
                        result["counterfactual"][feature]
                        if result is not None else None
                    )

                    delta = (
                        new - original
                        if new is not None else None
                    )

                    row[f"original_{feature}"] = original
                    row[f"cf_{feature}"] = new
                    row[f"delta_{feature}"] = delta

                    if delta is not None and delta != 0:
                        changed_features.append(feature)

                row["changed_features"] = (
                    ", ".join(changed_features)
                )

                results.append(row)

    results = pd.DataFrame(results)

    results.to_csv(
        "results/counterfactuals.csv",
        index=False
    )

    print("Saved counterfactual results.")


if __name__ == "__main__":
    main()