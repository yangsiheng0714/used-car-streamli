from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CURRENT_YEAR = 2024  # Kept consistent with the supplied course notebook.
PRICE_LOW_FLAG = 1
PRICE_HIGH_FLAG = 999_999
ODOMETER_ERROR_LIMIT = 9_999_999


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Read the source file without modifying it."""
    return pd.read_csv(path or DATA_DIR / "vehicles.csv")


def build_governance_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Deduplicate and add review/model-inclusion flags while retaining missing values."""
    before = len(raw)
    data = raw.drop_duplicates().copy()
    data["price_iqr_flag"] = False
    q1, q3 = data["price"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    data["price_iqr_flag"] = (data["price"] < lower) | (data["price"] > upper)
    data["price_business_flag"] = (data["price"] <= PRICE_LOW_FLAG) | (
        data["price"] >= PRICE_HIGH_FLAG
    )
    data["odometer_error_flag"] = data["odometer"] >= ODOMETER_ERROR_LIMIT
    data["include_in_model"] = ~data["price_business_flag"]

    # This feature is deterministic and uses the course notebook's reference year.
    data["car_age"] = CURRENT_YEAR - data["year"]
    summary = {
        "raw_rows": int(before),
        "duplicate_rows": int(raw.duplicated().sum()),
        "deduplicated_rows": int(len(data)),
        "price_iqr_q1": float(q1),
        "price_iqr_q3": float(q3),
        "price_iqr_lower": float(lower),
        "price_iqr_upper": float(upper),
        "price_iqr_flagged": int(data["price_iqr_flag"].sum()),
        "price_equals_1": int(data["price"].eq(1).sum()),
        "price_at_least_999999": int(data["price"].ge(999_999).sum()),
        "model_rows": int(data["include_in_model"].sum()),
        "odometer_error_flagged": int(data["odometer_error_flag"].sum()),
        "raw_missing_rates": raw.isna().mean().to_dict(),
        "governance_missing_rates": data[raw.columns].isna().mean().to_dict(),
    }
    return data, summary


def write_governance_outputs(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    governance, summary = build_governance_table(raw)
    governance.to_csv(OUTPUT_DIR / "governance_cars.csv", index=False)
    governance.to_csv(OUTPUT_DIR / "clean_cars.csv", index=False)
    (OUTPUT_DIR / "data_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    missing = pd.DataFrame(
        {
            "column": raw.columns,
            "dtype": raw.dtypes.astype(str).values,
            "missing_count": raw.isna().sum().values,
            "missing_rate": raw.isna().mean().values,
            "unique_count": raw.nunique(dropna=True).values,
        }
    )
    missing.to_csv(OUTPUT_DIR / "field_audit.csv", index=False)
    return governance, summary


def make_model_data(governance: pd.DataFrame, feature_set: str = "core") -> tuple[pd.DataFrame, list[str], list[str]]:
    """Create features without fitting any data-dependent preprocessing."""
    data = governance.loc[governance["include_in_model"]].copy()
    # Treat the known odometer sentinel as missing so the training-fold imputer handles it.
    data.loc[data["odometer_error_flag"], "odometer"] = np.nan

    numeric = ["car_age", "odometer"]
    categorical = ["manufacturer", "condition", "fuel", "transmission"]
    if feature_set in {"regional", "extended"}:
        categorical += ["region", "drive"]
    if feature_set in {"annual_mileage", "extended"}:
        # Placeholder column selects the feature branch; its value is recomputed
        # inside the Pipeline after fold-specific median imputation.
        data["annual_mileage"] = 0.0
        numeric += ["annual_mileage"]
    if feature_set == "model":
        categorical += ["model"]
    if feature_set == "size":
        categorical += ["size"]
    if feature_set not in {"core", "regional", "annual_mileage", "extended", "model", "size"}:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return data, numeric, categorical
