"""Audit the original CSV and write a cleaned copy for the training pipeline."""

import argparse
from pathlib import Path

import pandas as pd
import yaml

NUMERIC_FEATURES = [
    "distance_to_campus_km",
    "room_area_sqft",
    "sharing",
    "meals_per_day",
    "building_age_yr",
    "wifi_mbps",
]
FURNISHING_ALIASES = {"ful.": "full", "sem.": "semi", "unf.": "unfurnished"}


def audit_and_clean(raw, later, holdout, target):
    issues = {}
    cleaned = raw.copy()

    agreement = "rent_in_signed_agreement"
    leak = agreement in raw and agreement not in holdout
    issues["leaking_column"] = {"present": leak, "column": agreement if leak else None}

    duplicate_count = int(raw.duplicated().sum())
    issues["duplicate_rows"] = {"present": duplicate_count > 0, "count": duplicate_count or None}

    # A placeholder must recur and fall outside the clean reference range.
    sentinels = []
    for column in NUMERIC_FEATURES:
        reference = later[column]
        for value in (-999, -1, 999, 9999):
            count = int(raw[column].eq(value).sum())
            if count > 1 and (value < reference.min() or value > reference.max()):
                sentinels.append((column, value, count))
                cleaned[column] = cleaned[column].mask(cleaned[column].eq(value))

    column, value, count = max(sentinels, key=lambda item: item[2], default=(None, None, None))
    issues["sentinel_value"] = {
        "present": bool(sentinels), "column": column, "value": value, "count": count
    }

    # Confirm a candidate conversion using both the median and the upper tail.
    conversions = []
    for locality, group in cleaned.groupby("locality"):
        reference = later.loc[later["locality"].eq(locality)]
        if reference.empty:
            continue
        for column in ("building_age_yr", "distance_to_campus_km", "room_area_sqft"):
            quantiles = reference[column].quantile([0.5, 0.9])
            if (quantiles <= 0).any():
                continue
            ratios = group[column].quantile([0.5, 0.9]) / quantiles
            factors = sorted((10, 12, 60, 100, 1000), key=lambda value: abs(ratios.median() - value))
            for factor in factors:
                exact_age_units = group[column].dropna().mod(factor).eq(0).all()
                if column == "building_age_yr" and not exact_age_units:
                    continue
                if ratios.between(0.8 * factor, 1.25 * factor).all():
                    conversions.append((column, locality, factor))
                    break

    column, locality, factor = next(iter(conversions), (None, None, None))
    issues["unit_mixup"] = {
        "present": bool(conversions), "column": column, "group_value": locality, "factor": factor
    }
    for column, locality, factor in conversions:
        cleaned[column] = cleaned[column].where(
            cleaned["locality"].ne(locality), cleaned[column] / factor
        )

    # Find consecutive dates on which every reading had the same value.
    stuck_runs = []
    for column in NUMERIC_FEATURES:
        daily = raw.groupby("date")[column].agg(["min", "max", "count"])
        uniform = daily["min"].where(daily["min"].eq(daily["max"]) & daily["count"].gt(1))
        dates = pd.Series(pd.to_datetime(uniform.index), index=uniform.index)
        boundaries = uniform.ne(uniform.shift()) | dates.diff().dt.days.ne(1)
        for _, run in uniform.groupby(boundaries.cumsum()):
            if len(run) >= 7 and run.notna().all():
                stuck_runs.append((len(run), column, str(run.index[0]), str(run.index[-1])))

    _, column, start, end = max(stuck_runs, default=(0, None, None, None))
    issues["stuck_sensor"] = {
        "present": bool(stuck_runs), "column": column, "start_date": start, "end_date": end
    }
    for _, column, start, end in stuck_runs:
        cleaned[column] = cleaned[column].mask(cleaned["date"].between(start, end))

    # The signed agreement is useful for auditing the target, never for prediction.
    typo = pd.Series(False, index=raw.index)
    if leak:
        typo = raw[target].div(raw[agreement]).between(9.5, 10.5)
    typo_count = int(typo.sum())
    issues["target_typos"] = {"present": typo_count > 0, "count": typo_count or None}
    cleaned[target] = cleaned[target].astype(float).where(~typo, cleaned[target] / 10)

    normalized = raw["furnishing"].str.strip().str.lower().replace(FURNISHING_ALIASES)
    variants = bool((raw["furnishing"].fillna("") != normalized.fillna("")).any())
    issues["spelling_variants"] = {
        "present": variants,
        "column": "furnishing" if variants else None,
        "true_levels": int(normalized.nunique()) if variants else None,
    }
    cleaned["furnishing"] = normalized
    return cleaned.loc[~raw.duplicated()].drop(columns=[agreement], errors="ignore"), issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to the cleaned training CSV")
    args = parser.parse_args()
    config = yaml.safe_load(Path("params.yaml").read_text())
    data = config["data"]
    cleaned, issues = audit_and_clean(
        pd.read_csv(data["train"]),
        pd.read_csv(data["later"]),
        pd.read_csv(data["holdout"]),
        data["target"],
    )
    if args.output.resolve() in {Path(data[key]).resolve() for key in ("train", "later", "holdout")}:
        parser.error("Choose a separate output file for cleaned data.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    findings_path = Path(config["output"]["findings"])
    findings = yaml.safe_load(findings_path.read_text())
    findings["data_issues"] = issues
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False))
    print(f"Wrote {len(cleaned)} cleaned rows to {args.output}.")


if __name__ == "__main__":
    main()
