"""Shared feature engineering utilities for training and Streamlit inference."""

import re
import numpy as np
import pandas as pd


TARGET_COL = "JV_default_PCE"
JV_TARGETS = ["JV_default_Voc", "JV_default_Jsc", "JV_default_FF", "JV_default_PCE"]
FORMULA_COL = "Perovskite_composition_short_form"

BASE_FEATURE_COLS = [
    "Cell_stack_sequence",
    "Cell_architecture",
    "Substrate_stack_sequence",
    "ETL_stack_sequence",
    "ETL_deposition_procedure",
    "Perovskite_composition_a_ions",
    "Perovskite_composition_b_ions",
    "Perovskite_composition_c_ions",
    "Perovskite_composition_short_form",
    "Perovskite_additives_compounds",
    "Perovskite_additives_concentrations",
    "Perovskite_thickness",
    "Perovskite_deposition_number_of_deposition_steps",
    "Perovskite_deposition_procedure",
    "Perovskite_deposition_solvents",
    "Perovskite_deposition_quenching_induced_crystallisation",
    "Perovskite_deposition_thermal_annealing_temperature",
    "Perovskite_deposition_thermal_annealing_time",
    "HTL_stack_sequence",
    "HTL_deposition_procedure",
    "Backcontact_stack_sequence",
    "Backcontact_thickness_list",
    "Backcontact_deposition_procedure",
    "Encapsulation",
    "Encapsulation_stack_sequence",
]


def parse_chemical_formula(formula_str: str) -> dict[str, float]:
    """Parse element/cation tokens and stoichiometric counts from a perovskite formula."""
    if not isinstance(formula_str, str) or not formula_str.strip() or pd.isna(formula_str):
        return {}
    pattern = r"([A-Z][a-z]*|FA|MA)\s*([0-9]*\.?[0-9]*)"
    matches = re.findall(pattern, formula_str)
    elements: dict[str, float] = {}
    for elem, val in matches:
        coef = float(val) if val else 1.0
        key = f"elem_{elem}"
        elements[key] = elements.get(key, 0.0) + coef
    return elements


def extract_first_number(val) -> float:
    """Safely extract numeric value from mixed strings like '100.0' or 'Unknown >> 100.0'."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).replace(",", "").strip()
    if not s or s.lower() in {"unknown", "nan", "none", "n/a"}:
        return np.nan
    try:
        return float(s)
    except ValueError:
        match = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(match.group(0)) if match else np.nan


def detect_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Identify base columns that are genuinely numeric (>=90% parseable when non-null)."""
    numeric_cols = []
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
            continue
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue
        parsed = pd.to_numeric(non_null.astype("string").str.replace(",", "", regex=False), errors="coerce")
        if (parsed.notna().sum() / len(non_null)) >= 0.90:
            numeric_cols.append(col)
    return numeric_cols


def prepare_features(
    df_raw: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    elem_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Transform raw input dataframe into model-ready features with consistent columns.

    Returns (X_engineered, numeric_cols, elem_cols).
    """
    cols = [c for c in BASE_FEATURE_COLS if c in df_raw.columns]
    X = df_raw[cols].copy()

    # Normalize boolean-like string columns
    for bool_col in ["Perovskite_deposition_quenching_induced_crystallisation", "Encapsulation"]:
        if bool_col in X.columns:
            X[bool_col] = (
                X[bool_col]
                .astype("string")
                .str.strip()
                .str.lower()
                .map({"true": 1.0, "1": 1.0, "yes": 1.0, "false": 0.0, "0": 0.0, "no": 0.0})
            )

    # Convert annealing temp/time safely when formatted like 'Unknown >> 100.0'
    for mixed_num_col in [
        "Perovskite_deposition_thermal_annealing_temperature",
        "Perovskite_deposition_thermal_annealing_time",
        "Backcontact_thickness_list",
    ]:
        if mixed_num_col in X.columns:
            X[f"{mixed_num_col}_num"] = X[mixed_num_col].apply(extract_first_number)

    if numeric_cols is None:
        numeric_cols = detect_numeric_columns(X)

    for col in numeric_cols:
        if col in X.columns and not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col].astype("string").str.replace(",", "", regex=False), errors="coerce")

    # Ensure categorical columns are clean strings
    for col in X.columns:
        if col not in numeric_cols:
            X[col] = X[col].fillna("Unknown").astype(str).replace({"": "Unknown", "nan": "Unknown", "<NA>": "Unknown"})

    # Parse chemical formulas
    if FORMULA_COL in X.columns:
        parsed = X[FORMULA_COL].apply(parse_chemical_formula).apply(pd.Series).fillna(0.0)
    else:
        parsed = pd.DataFrame(index=X.index)

    if elem_cols is None:
        # Keep element columns that appear at least 10 times to avoid sparse noise
        elem_cols = [c for c in parsed.columns if (parsed[c] > 0).sum() >= 10]
        elem_cols.sort()

    for ec in elem_cols:
        X[ec] = parsed[ec] if ec in parsed.columns else 0.0

    # Enforce deterministic column order
    base_ordered = [c for c in X.columns if not c.startswith("elem_")]
    X = X[base_ordered + elem_cols]
    return X, numeric_cols, elem_cols
