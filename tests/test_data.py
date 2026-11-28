import pandas as pd

from shubhangi.data import audit_and_clean


def test_cleaning_corrects_target_and_keeps_raw_input():
    clean = pd.DataFrame(
        [
            {
                "date": "2026-01-01",
                "distance_to_campus_km": 2,
                "room_area_sqft": 220,
                "sharing": 2,
                "meals_per_day": 1,
                "building_age_yr": 10,
                "wifi_mbps": 100,
                "furnishing": "full",
                "locality": "Sector East",
                "rent_rs": 12000,
            }
        ]
    )
    raw = clean.assign(
        building_age_yr=120,
        furnishing=" FULL ",
        rent_rs=120000,
        rent_in_signed_agreement=12000,
    )
    result, issues = audit_and_clean(raw, clean, clean.drop(columns="rent_rs"), "rent_rs")
    assert issues["unit_mixup"]["factor"] == 12
    assert issues["target_typos"]["count"] == 1
    assert "rent_in_signed_agreement" not in result
    assert result.loc[0, ["building_age_yr", "furnishing", "rent_rs"]].tolist() == [
        10, "full", 12000
    ]
    assert raw.loc[0, "rent_rs"] == 120000
