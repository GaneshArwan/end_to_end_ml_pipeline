import numpy as np
import pandas as pd

from src.features import add_domain_features


def test_add_domain_features_columns_and_values():
    raw = pd.DataFrame(
        [
            {
                "MedInc": 5.0,
                "HouseAge": 30.0,
                "AveRooms": 6.0,
                "AveBedrms": 1.5,
                "Population": 900.0,
                "AveOccup": 3.0,
                "Latitude": 37.7749,
                "Longitude": -122.4194,
            }
        ]
    )
    out = add_domain_features(raw)

    for col in ("BedrmRatio", "Households", "DistSF", "DistLA", "CoastDist"):
        assert col in out.columns

    assert np.isclose(out.loc[0, "BedrmRatio"], 0.25)
    assert np.isclose(out.loc[0, "Households"], 300.0)
    assert np.isclose(out.loc[0, "DistSF"], 0.0)
    assert np.isclose(out.loc[0, "CoastDist"], 0.0)
    assert len(raw.columns) == 8


def test_add_domain_features_zero_guard():
    raw = pd.DataFrame(
        [
            {
                "MedInc": 2.0,
                "HouseAge": 10.0,
                "AveRooms": 0.0,
                "AveBedrms": 1.0,
                "Population": 100.0,
                "AveOccup": 0.0,
                "Latitude": 34.0522,
                "Longitude": -118.2437,
            }
        ]
    )
    out = add_domain_features(raw)
    assert np.isfinite(out["BedrmRatio"]).all()
    assert np.isfinite(out["Households"]).all()
    assert np.isclose(out.loc[0, "DistLA"], 0.0)
