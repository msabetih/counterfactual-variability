import numpy as np
import pandas as pd

from itertools import combinations, product


MUTABLE = [
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score"
]

DIRECTIONS = {
    "income_annum": "increase",
    "loan_amount": "decrease",
    "loan_term": "both",
    "cibil_score": "increase"
}

GRID_SIZE = 21


def calculate_scales(X_train):

    data = X_train[MUTABLE]

    scales = {
        "range": data.max() - data.min(),
        "std": data.std(ddof=0),
        "mad": (data - data.median()).abs().median()
    }

    for name, values in scales.items():
        if (values <= 0).any():
            raise ValueError(
                f"Zero normalization factor in {name}"
            )

    return scales


def create_feature_grid(X_train):

    grids = {}

    for feature in MUTABLE:
        grids[feature] = np.unique(
            np.quantile(
                X_train[feature],
                np.linspace(0, 1, GRID_SIZE),
                method="nearest"
            )
        )

    return grids


def generate_candidates(applicant, grids):

    allowed = {}

    for feature in MUTABLE:
        current = applicant[feature]
        values = grids[feature]

        direction = DIRECTIONS[feature]

        if direction == "increase":
            values = values[values > current]

        elif direction == "decrease":
            values = values[values < current]

        else:
            values = values[values != current]

        allowed[feature] = values

    rows = []

    # Consider changes to one or two features
    for num_features in [1, 2]:

        for features in combinations(
            MUTABLE, num_features
        ):

            possibilities = [
                allowed[f] for f in features
            ]

            for values in product(*possibilities):

                candidate = applicant.to_dict()

                for feature, value in zip(
                    features, values
                ):
                    candidate[feature] = value

                rows.append(candidate)

    return pd.DataFrame(
        rows,
        columns=applicant.index
    )


def find_counterfactuals(
    model, applicant, candidates, scales
):

    if candidates.empty:
        return {}

    # Identify candidates resulting in approval
    predictions = model.predict(candidates)

    valid = candidates.loc[predictions == 1]

    if valid.empty:
        return {}

    differences = (
        valid[MUTABLE] - applicant[MUTABLE]
    ).abs()

    explanations = {}

    # Re-rank the same approved candidates
    # using each normalization method
    for method, scale in scales.items():

        distances = differences.div(scale).sum(axis=1)

        best_position = distances.to_numpy().argmin()

        best = valid.iloc[best_position]

        explanations[method] = {
            "counterfactual": best,
            "distance": float(
                distances.iloc[best_position]
            )
        }

    return explanations