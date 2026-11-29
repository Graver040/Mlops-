"""Write holdout predictions from the MLflow champion."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from ..src.mp265.train import FEATURES, MODEL_NAME, read_yaml


def generate_predictions():
    config = read_yaml("params.yaml")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    holdout = pd.read_csv(config["data"]["holdout"], dtype={"record_id": str})
    output = Path(config["output"]["holdout_predictions"])
    output.parent.mkdir(parents=True, exist_ok=True)
    holdout[["record_id"]].assign(prediction=model.predict(holdout[FEATURES])).to_csv(
        output, index=False
    )
    print(f"Wrote {len(holdout)} predictions to {output}.")


if __name__ == "__main__":
    generate_predictions()
