import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def load_data():
    df = pd.read_csv("data/loan_approval_dataset.csv")

    # Remove whitespace from column names and strings
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object"):
        df[col] = df[col].str.strip()

    # Preserve ID for identifying individual applicants
    df = df.set_index("loan_id")

    # Encode categorical features
    df["education"] = df["education"].map({
        "Graduate": 1,
        "Not Graduate": 0
    })

    df["self_employed"] = df["self_employed"].map({
        "Yes": 1,
        "No": 0
    })

    df["loan_status"] = df["loan_status"].map({
        "Approved": 1,
        "Rejected": 0
    })

    if df.isna().any().any():
        raise ValueError("Check missing values or unexpected labels.")

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    # Avoid duplicate feature vectors crossing splits
    keep = ~X.duplicated(keep=False)
    X = X.loc[keep]
    y = y.loc[keep]

    print("Dataset size:", len(X))
    print("Class distribution:")
    print(y.value_counts())

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )