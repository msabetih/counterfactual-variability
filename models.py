import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)
from sklearn.metrics import accuracy_score, f1_score

from data import SEED

TOLERANCE = 0.02


def train_models(X_train, X_test, y_train, y_test):

    configs = {
        "Logistic Regression": (
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000)
            ),
            {
                "logisticregression__C": [0.1, 1, 10]
            }
        ),

        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {
                "max_depth": [3, 5, 8, None],
                "min_samples_leaf": [1, 5, 10]
            }
        ),

        "Random Forest": (
            RandomForestClassifier(random_state=SEED),
            {
                "n_estimators": [100, 200],
                "max_depth": [5, 10, None]
            }
        ),

        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {
                "n_estimators": [50, 100],
                "max_depth": [2, 3],
                "learning_rate": [0.05, 0.1]
            }
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    models = {}
    results = []

    for name, (model, params) in configs.items():
        print("Training:", name)

        search = GridSearchCV(
            model,
            params,
            scoring="f1",
            cv=cv,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        models[name] = best_model

        predictions = best_model.predict(X_test)

        results.append({
            "model": name,
            "cv_f1": search.best_score_,
            "test_accuracy": accuracy_score(
                y_test, predictions
            ),
            "test_f1": f1_score(
                y_test, predictions
            ),
            "parameters": str(search.best_params_)
        })

    performance = pd.DataFrame(results)

    best_f1 = performance["cv_f1"].max()

    performance["selected"] = (
        performance["cv_f1"] >= best_f1 - TOLERANCE
    )

    selected_names = performance.loc[
        performance["selected"], "model"
    ]

    selected_models = {
        name: models[name]
        for name in selected_names
    }

    performance.to_csv(
        "results/model_performance.csv",
        index=False
    )

    print(performance.to_string(index=False))

    return selected_models