"""Evaluate and retrain: python -m src.mp265.monitor CLEANED.csv."""

import argparse
from hashlib import sha256
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from .train import (
    FEATURES,
    MODEL_NAME,
    NUMERIC,
    build_model,
    configure_tracking,
    read_cleaned,
    read_yaml,
    save_champion,
    write_findings,
)


def population_stability_index(baseline, current):
    """Use ten equal-width bins learned from the baseline, with open tails."""
    baseline = baseline.dropna().to_numpy()
    current = current.dropna().to_numpy()
    if not len(baseline) or not len(current):
        raise ValueError("PSI requires observed values in both datasets.")
    lower, upper = baseline.min(), baseline.max()
    if lower == upper:
        lower, upper = lower - 0.5, upper + 0.5
    edges = np.linspace(lower, upper, 11)
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(baseline, bins=edges)[0] / len(baseline)
    actual = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.maximum(expected, 1e-6)
    actual = np.maximum(actual, 1e-6)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def monitor(cleaned_path):
    config = read_yaml("params.yaml")
    target = config["data"]["target"]
    output = config["output"]
    findings = read_yaml(output["findings"])
    cleaned = read_cleaned(cleaned_path, target)
    later = read_cleaned(config["data"]["later"], target)
    split = int(len(later) * 0.7)
    if not 0 < split < len(later):
        raise ValueError("At least two later rows are required.")

    configure_tracking()
    client = MlflowClient()
    run_id = findings["tracking"]["best_run_id"]
    if not run_id:
        raise RuntimeError("Run training before monitoring.")
    versions = client.search_model_versions(f"name = '{MODEL_NAME}' and run_id = '{run_id}'")
    if not versions:
        raise RuntimeError(f"No registered v1 found for run {run_id}.")
    v1_version = max(versions, key=lambda item: int(item.version)).version
    v1 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{v1_version}")
    alpha = float(client.get_run(run_id).data.params["alpha"])

    psi = {
        column: population_stability_index(cleaned[column], later[column])
        for column in [*NUMERIC, target]
    }
    errors = (later[target].to_numpy() - v1.predict(later[FEATURES]))
    group_mae = pd.Series(abs(errors), index=later.index).groupby(later["locality"]).mean()
    mae_by_group = {str(group): float(mae) for group, mae in group_mae.items()}

    update = pd.concat([cleaned, later.iloc[:split]], ignore_index=True)
    check = later.iloc[split:]
    v2 = build_model(alpha)
    v2.fit(update[FEATURES], update[target])
    mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[FEATURES])))
    mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[FEATURES])))
    promote = mae_v1 > 0 and mae_v2 <= 0.85 * mae_v1

    data_hash = sha256(Path(config["data"]["train"]).read_bytes()).hexdigest()
    with mlflow.start_run(run_name="v2-retrain"):
        mlflow.log_params({"alpha": alpha, "data_sha256": data_hash})
        mlflow.log_metrics({"mae_v1_on_check": mae_v1, "mae_v2_on_check": mae_v2})
        logged = mlflow.sklearn.log_model(
            v2, name="model", serialization_format="cloudpickle"
        )
    v2_version = mlflow.register_model(logged.model_uri, MODEL_NAME).version

    champion, champion_version = (v2, v2_version) if promote else (v1, v1_version)
    save_champion(champion, output["champion_model"], client, champion_version)
    findings["tracking"]["champion_version"] = int(champion_version)
    findings["monitoring"].update(
        psi=psi,
        most_drifted_feature=max(NUMERIC, key=psi.__getitem__),
        mae_by_group=mae_by_group,
        worst_served_group=max(mae_by_group, key=mae_by_group.__getitem__),
        mae_v1_on_check=mae_v1,
        mae_v2_on_check=mae_v2,
        decision="promote" if promote else "keep",
    )
    write_findings(output["findings"], findings)
    print(f"Check MAE: v1 {mae_v1:.2f}, v2 {mae_v2:.2f}. Champion: version {champion_version}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cleaned_csv", help="Same cleaned CSV supplied to training")
    monitor(parser.parse_args().cleaned_csv)
