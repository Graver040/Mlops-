
import pandas as pd


TARGET = "rent_rs"

LEAKAGE_COLUMNS = [
    "rent_in_signed_agreement",
    "record_id",
]


def separate_features_target(df, has_target=True):
    """
    Separate model input features from the target.
    Remove identifier and leakage columns safely.
    """
    df = df.copy()

    columns_to_drop = [
        col for col in LEAKAGE_COLUMNS
        if col in df.columns
    ]

    if has_target:
        y = df[TARGET]
        X = df.drop(columns=columns_to_drop + [TARGET])
        return X, y

    X = df.drop(columns=columns_to_drop)
    return X
