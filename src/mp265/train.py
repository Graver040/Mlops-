"""Train v1 from audited, cleaned data: python -m src.mp265.train CLEANED.csv."""

import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "distance_to_campus_km",
    "room_area_sqft",
    "sharing",
    "meals_per_day",
    "building_age_yr",
    "wifi_mbps",
]
CATEGORICAL = ["furnishing", "locality"]
FEATURES = NUMERIC + CATEGORICAL
EXPERIMENT = "mp265-rent"
MODEL_NAME = "mp265-rent"
ALPHAS = (0.1, 1.0, 10.0)


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_findings(path, findings):
    Path(path).write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")


def read_cleaned(path, target):
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.loc[:, ["date", *FEATURES, target]].sort_values("date", kind="stable")


def build_model(alpha):
    preprocessing = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(), StandardScaler()), NUMERIC),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                CATEGORICAL,
            ),
        ]
    )
    return make_pipeline(preprocessing, Ridge(alpha=alpha))


def configure_tracking():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT)


def save_champion(model, output_path, client, version):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    client.set_registered_model_alias(MODEL_NAME, "champion", version)


def train(cleaned_path):
    config = read_yaml("params.yaml")
    target = config["data"]["target"]
    output = config["output"]
    findings = read_yaml(output["findings"])
    cleaned = read_cleaned(cleaned_path, target)
    split = int(len(cleaned) * 0.8)
    if not 0 < split < len(cleaned):
        raise ValueError("At least two cleaned training rows are required.")

    fit, validation = cleaned.iloc[:split], cleaned.iloc[split:]
    data_hash = sha256(Path(config["data"]["train"]).read_bytes()).hexdigest()
    configure_tracking()

    scores = []
    for alpha in ALPHAS:
        model = build_model(alpha)
        model.fit(fit[FEATURES], fit[target])
        mae = mean_absolute_error(validation[target], model.predict(validation[FEATURES]))
        with mlflow.start_run(run_name=f"ridge-alpha-{alpha}") as run:
            mlflow.log_params({"alpha": alpha, "data_sha256": data_hash})
            mlflow.log_metric("mae_validation", mae)
            scores.append((mae, alpha, run.info.run_id))

    mae, alpha, run_id = min(scores)
    model = build_model(alpha)
    model.fit(cleaned[FEATURES], cleaned[target])
    with mlflow.start_run(run_id=run_id):
        logged = mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle"
        )

    version = mlflow.register_model(logged.model_uri, MODEL_NAME).version
    save_champion(model, output["champion_model"], MlflowClient(), version)
    findings["tracking"].update(
        experiment_name=EXPERIMENT,
        best_run_id=run_id,
        registered_model_name=MODEL_NAME,
        champion_version=int(version),
    )
    write_findings(output["findings"], findings)
    print(f"v1 registered as version {version}. Validation MAE: {mae:.2f} rupees.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cleaned_csv", help="Cleaned copy of the original training CSV")
    train(parser.parse_args().cleaned_csv)
