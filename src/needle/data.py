"""Data loading and preparation utilities for BankSim."""
from pathlib import Path

from math import isfinite
import pandas as pd

COLUMNS = (
    "step", "customer", "age", "gender", "zipcodeOri", "merchant",
    "zipMerchant", "category", "amount", "fraud",
)
PREPARED_COLUMNS = tuple(column for column in COLUMNS if column not in ("zipcodeOri", "zipMerchant"))
ENRICHMENT_COLUMNS = (
    "customer_prior_tx_count",
    "merchant_prior_tx_count",
    "customer_merchant_prior_tx_count",
)
STRING_COLUMNS = ("customer", "age", "gender", "zipcodeOri", "merchant", "zipMerchant", "category")
ZIP_COLUMNS = ("zipcodeOri", "zipMerchant")
LEVELS = {
    "age": set("0123456U"),
    "gender": set("EFMU"),
    "category": {
        "es_barsandrestaurants", "es_contents", "es_fashion", "es_food",
        "es_health", "es_home", "es_hotelservices", "es_hyper", "es_leisure",
        "es_otherservices", "es_sportsandtoys", "es_tech", "es_transportation",
        "es_travel", "es_wellnessandbeauty",
    },
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the primary CSV without writing to disk or stripping literal quotes."""
    return pd.read_csv(path)


def prepare_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a new analytical table, preserving all rows and row order.

    Apply the documented string, type and constant-column transformations.

    Remove one balanced pair of surrounding single quotes from strings; retain
    identifiers and categorical codes as strings. Drop ZIP fields only after
    verifying each is constant. Reject missingness, duplicates, unknown levels,
    malformed identifiers, nonfinite/negative amounts and invalid target/steps.
    Zero amounts and unusually large amounts are retained. The function expects
    the raw ten-column schema, rather than its own eight-column output.
    """
    if tuple(raw.columns) != COLUMNS:
        raise ValueError(f"Expected ordered schema {COLUMNS}")
    if raw.empty or raw.isna().any().any():
        raise ValueError("Empty data or missing values require investigation")
    if raw.duplicated().any():
        raise ValueError("Exact duplicate rows require investigation; none are dropped")
    out = raw.copy(deep=True)
    for column in STRING_COLUMNS:
        if not out[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{column}: expected strings")
        out[column] = out[column].astype("string").str.replace(r"^'(.*)'$", r"\1", regex=True)
        if out[column].str.contains("'", regex=False).any() or (
            out[column].str.strip().ne(out[column]) | out[column].eq("")
        ).any():
            raise ValueError(f"{column}: malformed quotes, whitespace or empty strings")
    for column, levels in LEVELS.items():
        if not out[column].isin(levels).all():
            raise ValueError(f"{column}: unrecognized categorical level")
    for column, pattern in {"customer": r"C\d+", "merchant": r"M\d+", "zipcodeOri": r"\d{5}", "zipMerchant": r"\d{5}"}.items():
        if not out[column].str.fullmatch(pattern).all():
            raise ValueError(f"{column}: unexpected code format")
    for column in ("step", "amount", "fraud"):
        if not pd.api.types.is_numeric_dtype(out[column]) or pd.api.types.is_bool_dtype(out[column]):
            raise ValueError(f"{column}: expected numeric values")
        if not out[column].map(isfinite).all():
            raise ValueError(f"{column}: nonfinite values")
    if not out["fraud"].isin([0, 1]).all():
        raise ValueError("fraud: target must be binary")
    if (out["amount"] < 0).any():
        raise ValueError("amount: negative values")
    if ((out["step"] < 0) | (out["step"] % 1 != 0) | (out["step"] >= 2**63)).any():
        raise ValueError("step: expected nonnegative int64 simulation time steps")
    if any(out[column].nunique() != 1 for column in ZIP_COLUMNS):
        raise ValueError("ZIP columns are not constant; reconsider their removal")
    if out.duplicated().any():
        raise ValueError("Quote normalization creates duplicates; investigate")
    out = out.drop(columns=list(ZIP_COLUMNS))
    return out.astype({"step": "int64", "fraud": "int8", "amount": "float64"})


def enrich_transactions(prepared: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-safe prior-step transaction counts to a prepared table.

    Counts use only rows whose simulation step is strictly smaller than the
    current row's step. Rows for the same entity and step therefore receive the
    same value. The input may be unsorted and is never mutated; its rows,
    original columns, values and order are preserved.
    """
    if tuple(prepared.columns) != PREPARED_COLUMNS:
        raise ValueError(f"Expected ordered prepared schema {PREPARED_COLUMNS}")
    if prepared.empty or prepared[["step", "customer", "merchant"]].isna().any().any():
        raise ValueError("Enrichment requires nonempty customer, merchant and step values")
    if not pd.api.types.is_integer_dtype(prepared["step"]) or (prepared["step"] < 0).any():
        raise ValueError("step: expected nonnegative integers")

    out = prepared.copy(deep=True)

    def prior_count(keys: list[str], feature: str) -> None:
        group_columns = [*keys, "step"]
        step_counts = (
            out.groupby(group_columns, sort=False, observed=True)
            .size()
            .rename("_step_count")
            .reset_index()
            .sort_values(group_columns, kind="stable")
        )
        grouper = keys[0] if len(keys) == 1 else keys
        step_counts[feature] = (
            step_counts.groupby(grouper, sort=False, observed=True)["_step_count"].cumsum()
            - step_counts["_step_count"]
        )
        lookup = step_counts.set_index(group_columns)[feature]
        row_keys = pd.MultiIndex.from_frame(out[group_columns])
        out[feature] = lookup.reindex(row_keys).to_numpy(dtype="int64")

    prior_count(["customer"], "customer_prior_tx_count")
    prior_count(["merchant"], "merchant_prior_tx_count")
    prior_count(["customer", "merchant"], "customer_merchant_prior_tx_count")
    return out
