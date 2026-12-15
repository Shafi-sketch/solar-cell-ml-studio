"""Offline training pipeline for the Solar Cell ML Prototype.

Trains all models from 'Solar Cell data set.csv' and saves compressed
artifacts under './artifacts/' for fast loading in the Streamlit web app.
"""

import json
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_utils import (
    BASE_FEATURE_COLS,
    JV_TARGETS,
    TARGET_COL,
    prepare_features,
)

RANDOM_STATE = 42
DATA_PATH = "Solar Cell data set.csv"
ARTIFACTS_DIR = "artifacts"


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=True)
    except TypeError:
        onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse=True)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", onehot),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def main() -> None:
    t0 = time.time()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print(f"Loading dataset: {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    for col in JV_TARGETS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    measured_mask = df["JV_measured"].astype("string").str.lower().isin(["true", "1", "yes"])
    model_df = df.loc[measured_mask & df[TARGET_COL].notna()].copy()
    print(f"Usable measured records: {len(model_df)} / {len(df)}")

    # Prepare features consistently
    X, numeric_cols, elem_cols = prepare_features(model_df)
    y = model_df[TARGET_COL].astype(float).copy()

    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    # 1. Compare baseline vs ML models for PCE
    print("Training PCE regression models (Dummy, Ridge, Extra Trees)...")
    models = {
        "Dummy Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=10.0),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=60,
            max_depth=22,
            min_samples_leaf=4,
            max_features=0.5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    model_metrics = []
    fitted_models = {}
    for name, est in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
                ("model", est),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted_models[name] = pipe
        model_metrics.append(
            {
                "Model": name,
                "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                "R2": round(float(r2_score(y_test, preds)), 4),
            }
        )
        print(f"  {name}: {model_metrics[-1]}")

    best_pce_model = fitted_models["Extra Trees"]
    joblib.dump(best_pce_model, os.path.join(ARTIFACTS_DIR, "pce_model.joblib"), compress=3)

    # Feature importances from Extra Trees
    pre_fitted = best_pce_model.named_steps["preprocessor"]
    et_fitted = best_pce_model.named_steps["model"]
    encoded_names = pre_fitted.get_feature_names_out()
    imp_series = pd.Series(et_fitted.feature_importances_, index=encoded_names).sort_values(ascending=False)
    top_importances = [
        {"feature": str(k).replace("num__", "").replace("cat__", ""), "importance": round(float(v), 5)}
        for k, v in imp_series.head(20).items()
    ]

    # Sample actual vs predicted for scatter plot
    y_pred_test = best_pce_model.predict(X_test)
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(y_test), size=min(1500, len(y_test)), replace=False)
    test_scatter = pd.DataFrame(
        {
            "Actual_PCE": np.round(y_test.iloc[sample_idx].values, 3),
            "Predicted_PCE": np.round(y_pred_test[sample_idx], 3),
        }
    )
    test_scatter.to_csv(os.path.join(ARTIFACTS_DIR, "test_predictions_sample.csv"), index=False)

    # 2. Multi-output JV model (Voc, Jsc, FF, PCE)
    print("Training Multi-Output JV model (Voc, Jsc, FF, PCE)...")
    multi_df = model_df.dropna(subset=JV_TARGETS).copy()
    X_multi = X.loc[multi_df.index].copy()
    y_multi = multi_df[JV_TARGETS].astype(float).copy()
    X_m_train, X_m_test, y_m_train, y_m_test = train_test_split(
        X_multi, y_multi, test_size=0.20, random_state=RANDOM_STATE
    )
    multi_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            (
                "multi_regressor",
                MultiOutputRegressor(
                    ExtraTreesRegressor(
                        n_estimators=45,
                        max_depth=20,
                        min_samples_leaf=5,
                        max_features=0.5,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )
    multi_pipeline.fit(X_m_train, y_m_train)
    y_m_pred = multi_pipeline.predict(X_m_test)
    multi_metrics = []
    for idx, col in enumerate(JV_TARGETS):
        multi_metrics.append(
            {
                "Target": col.replace("JV_default_", ""),
                "MAE": round(float(mean_absolute_error(y_m_test.iloc[:, idx], y_m_pred[:, idx])), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_m_test.iloc[:, idx], y_m_pred[:, idx]))), 4),
                "R2": round(float(r2_score(y_m_test.iloc[:, idx], y_m_pred[:, idx])), 4),
            }
        )
    print("  Multi-output metrics:", multi_metrics)
    joblib.dump(multi_pipeline, os.path.join(ARTIFACTS_DIR, "multi_jv_model.joblib"), compress=3)

    # 3. Uncertainty Quantification (95% prediction interval)
    print("Training Quantile Regression uncertainty models (2.5% and 97.5%)...")
    # Subsample 20k rows if large so GradientBoosting quantile training stays fast
    u_n = min(20000, len(X_train))
    X_u = X_train.sample(u_n, random_state=RANDOM_STATE)
    y_u = y_train.loc[X_u.index]

    lower_pipe = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", GradientBoostingRegressor(loss="quantile", alpha=0.025, n_estimators=80, max_depth=4, random_state=RANDOM_STATE)),
        ]
    )
    upper_pipe = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", GradientBoostingRegressor(loss="quantile", alpha=0.975, n_estimators=80, max_depth=4, random_state=RANDOM_STATE)),
        ]
    )
    lower_pipe.fit(X_u, y_u)
    upper_pipe.fit(X_u, y_u)
    joblib.dump(lower_pipe, os.path.join(ARTIFACTS_DIR, "quantile_lower.joblib"), compress=3)
    joblib.dump(upper_pipe, os.path.join(ARTIFACTS_DIR, "quantile_upper.joblib"), compress=3)

    # 4. Anomaly Detection (Isolation Forest)
    print("Training Isolation Forest anomaly detector...")
    anom_n = min(12000, len(X))
    X_anom = X.sample(anom_n, random_state=RANDOM_STATE)
    y_anom = y.loc[X_anom.index]

    anom_pre = make_preprocessor(numeric_features, categorical_features)
    X_anom_enc = anom_pre.fit_transform(X_anom)
    iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=RANDOM_STATE, n_jobs=-1)
    anom_labels = iso.fit_predict(X_anom_enc)
    anom_scores = iso.decision_function(X_anom_enc)

    joblib.dump({"preprocessor": anom_pre, "iso": iso}, os.path.join(ARTIFACTS_DIR, "anomaly_bundle.joblib"), compress=3)

    anom_df = model_df.loc[
        X_anom.index,
        [
            "Cell_architecture",
            "Perovskite_composition_short_form",
            "ETL_stack_sequence",
            "HTL_stack_sequence",
            "Backcontact_stack_sequence",
            "Perovskite_deposition_procedure",
            "JV_default_PCE",
        ],
    ].copy()
    anom_df["Anomaly_Score"] = np.round(anom_scores, 4)
    anom_df["Is_Anomaly"] = anom_labels == -1
    flagged_anomalies = (
        anom_df[anom_df["Is_Anomaly"]]
        .sort_values("Anomaly_Score")
        .head(40)
        .drop(columns=["Is_Anomaly"])
    )
    flagged_anomalies.to_csv(os.path.join(ARTIFACTS_DIR, "flagged_anomalies.csv"), index=False)

    # 5. Composition Clustering (PCA + KMeans)
    print("Training PCA + KMeans composition clustering...")
    clust_n = min(10000, len(X_train))
    X_cl = X_train.sample(clust_n, random_state=RANDOM_STATE)
    y_cl = y_train.loc[X_cl.index]

    cl_pre = make_preprocessor(numeric_features, categorical_features)
    X_cl_enc = cl_pre.fit_transform(X_cl)
    if hasattr(X_cl_enc, "toarray"):
        X_cl_enc = X_cl_enc.toarray()

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_cl_enc)
    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init="auto")
    clusters = kmeans.fit_predict(X_pca)

    joblib.dump(
        {"preprocessor": cl_pre, "pca": pca, "kmeans": kmeans},
        os.path.join(ARTIFACTS_DIR, "cluster_bundle.joblib"),
        compress=3,
    )

    cluster_sample = pd.DataFrame(
        {
            "PC1": np.round(X_pca[:, 0], 4),
            "PC2": np.round(X_pca[:, 1], 4),
            "Cluster": clusters.astype(int),
            "PCE": np.round(y_cl.values, 3),
            "Architecture": X_cl["Cell_architecture"].values,
            "Composition": X_cl["Perovskite_composition_short_form"].values,
            "HTL": X_cl["HTL_stack_sequence"].values,
        }
    )
    cluster_sample_viz = cluster_sample.sample(min(2500, len(cluster_sample)), random_state=RANDOM_STATE)
    cluster_sample_viz.to_csv(os.path.join(ARTIFACTS_DIR, "cluster_sample.csv"), index=False)

    cluster_stats = (
        cluster_sample.groupby("Cluster")["PCE"]
        .agg(["count", "mean", "median", "max"])
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    # 6. Precompute EDA distribution & UI metadata
    pce_hist_counts, pce_hist_edges = np.histogram(y.values, bins=30)
    eda_pce_sample = pd.DataFrame(
        {
            "PCE": np.round(y.sample(min(4000, len(y)), random_state=RANDOM_STATE).values, 3),
            "Architecture": model_df.loc[y.sample(min(4000, len(y)), random_state=RANDOM_STATE).index, "Cell_architecture"].values,
        }
    )
    eda_pce_sample.to_csv(os.path.join(ARTIFACTS_DIR, "eda_sample.csv"), index=False)

    # Dropdown options & defaults for the 25 base columns
    cat_options = {}
    defaults = {}
    for col in BASE_FEATURE_COLS:
        if col not in model_df.columns:
            continue
        if col in ["Perovskite_deposition_quenching_induced_crystallisation", "Encapsulation"]:
            defaults[col] = "FALSE"
            cat_options[col] = ["FALSE", "TRUE"]
        elif col in numeric_cols or f"{col}_num" in X.columns:
            num_series = pd.to_numeric(X[col] if col in numeric_cols else X[f"{col}_num"], errors="coerce")
            med = float(num_series.median()) if num_series.notna().any() else 0.0
            defaults[col] = round(med, 3)
        else:
            vc = model_df[col].fillna("Unknown").astype(str).replace({"": "Unknown"}).value_counts()
            top_vals = [v for v in vc.head(35).index.tolist() if v]
            cat_options[col] = top_vals
            defaults[col] = top_vals[0] if top_vals else "Unknown"

    # Curate 3 real example cells from test set for 1-click demos
    presets = {}
    test_raw = model_df.loc[X_test.index]
    high_nip = test_raw[(test_raw["Cell_architecture"] == "nip") & (test_raw[TARGET_COL] >= 20.0)]
    high_pin = test_raw[(test_raw["Cell_architecture"] == "pin") & (test_raw[TARGET_COL] >= 19.0)]
    lead_free = test_raw[test_raw["Perovskite_composition_b_ions"].astype(str).str.contains("Sn", na=False)]

    for key, subset in [
        ("High-Efficiency n-i-p Cell", high_nip),
        ("High-Efficiency p-i-n Cell", high_pin),
        ("Tin-Based (Lead-Free) Cell", lead_free),
    ]:
        if len(subset) > 0:
            row = subset.iloc[0]
            preset_dict = {}
            for col in BASE_FEATURE_COLS:
                val = row[col]
                if pd.isna(val) or str(val).strip() == "":
                    preset_dict[col] = defaults.get(col, "Unknown")
                elif isinstance(defaults.get(col), float):
                    # Check numeric extract
                    from ml_utils import extract_first_number
                    num_v = extract_first_number(val)
                    preset_dict[col] = round(num_v, 3) if not np.isnan(num_v) else defaults[col]
                else:
                    preset_dict[col] = str(val).strip()
            preset_dict["_actual_PCE"] = round(float(row[TARGET_COL]), 2)
            presets[key] = preset_dict

    metadata = {
        "total_rows": int(len(df)),
        "usable_rows": int(len(model_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "numeric_cols": numeric_cols,
        "elem_cols": elem_cols,
        "cat_options": cat_options,
        "defaults": defaults,
        "presets": presets,
        "model_metrics": model_metrics,
        "multi_metrics": multi_metrics,
        "top_importances": top_importances,
        "cluster_stats": cluster_stats,
        "pce_stats": {
            "mean": round(float(y.mean()), 2),
            "median": round(float(y.median()), 2),
            "std": round(float(y.std()), 2),
            "max": round(float(y.max()), 2),
        },
        "pce_hist": {
            "counts": pce_hist_counts.tolist(),
            "edges": [round(float(e), 2) for e in pce_hist_edges.tolist()],
        },
    }

    with open(os.path.join(ARTIFACTS_DIR, "ui_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved artifact sizes:")
    for fname in sorted(os.listdir(ARTIFACTS_DIR)):
        fpath = os.path.join(ARTIFACTS_DIR, fname)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  {fname}: {size_mb:.2f} MB")

    print(f"\nTraining complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
