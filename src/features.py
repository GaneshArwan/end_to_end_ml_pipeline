"""Domain-engineered spatial and housing ratio features for California Housing."""

import numpy as np
import pandas as pd

_REQUIRED_COLUMNS = frozenset(
    {
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    }
)


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive bedroom ratio, household count, and coastal metro distances.

    Preserves the original 8 raw columns so API and UI inputs remain unchanged.
    """
    enriched = df.copy()
    if not _REQUIRED_COLUMNS.issubset(enriched.columns):
        return enriched

    enriched["BedrmRatio"] = enriched["AveBedrms"] / np.maximum(
        enriched["AveRooms"], 1e-6
    )
    enriched["Households"] = enriched["Population"] / np.maximum(
        enriched["AveOccup"], 1e-6
    )
    enriched["DistSF"] = np.hypot(
        enriched["Latitude"] - 37.7749, enriched["Longitude"] + 122.4194
    )
    enriched["DistLA"] = np.hypot(
        enriched["Latitude"] - 34.0522, enriched["Longitude"] + 118.2437
    )
    enriched["CoastDist"] = np.minimum(enriched["DistSF"], enriched["DistLA"])
    return enriched
