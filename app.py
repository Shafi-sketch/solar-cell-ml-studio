"""Clean, interactive Streamlit Web Application for Solar Cell Performance Prediction."""

import json
import os
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_utils import BASE_FEATURE_COLS, parse_chemical_formula, prepare_features

ARTIFACTS_DIR = "artifacts"

st.set_page_config(
    page_title="Solar Cell ML Studio",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .jv-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 12px;
        text-align: center;
    }
    .jv-label {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .jv-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .jv-unit {
        font-size: 0.78rem;
        color: #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    return {
        "pce": joblib.load(os.path.join(ARTIFACTS_DIR, "pce_model.joblib")),
        "multi": joblib.load(os.path.join(ARTIFACTS_DIR, "multi_jv_model.joblib")),
        "q_low": joblib.load(os.path.join(ARTIFACTS_DIR, "quantile_lower.joblib")),
        "q_high": joblib.load(os.path.join(ARTIFACTS_DIR, "quantile_upper.joblib")),
        "anomaly": joblib.load(os.path.join(ARTIFACTS_DIR, "anomaly_bundle.joblib")),
        "cluster": joblib.load(os.path.join(ARTIFACTS_DIR, "cluster_bundle.joblib")),
    }


@st.cache_data
def load_metadata():
    with open(os.path.join(ARTIFACTS_DIR, "ui_metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_artifact(filename: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(ARTIFACTS_DIR, filename))


def check_artifacts_exist() -> bool:
    required = [
        "pce_model.joblib",
        "multi_jv_model.joblib",
        "quantile_lower.joblib",
        "quantile_upper.joblib",
        "anomaly_bundle.joblib",
        "cluster_bundle.joblib",
        "ui_metadata.json",
    ]
    return all(os.path.exists(os.path.join(ARTIFACTS_DIR, f)) for f in required)


def safe_float(val, fallback: float, min_v: float | None = None, max_v: float | None = None) -> float:
    try:
        num = fallback if (val is None or str(val).strip() == "") else float(val)
    except (TypeError, ValueError):
        num = fallback
    if min_v is not None:
        num = max(min_v, num)
    if max_v is not None:
        num = min(max_v, num)
    return num


def clean_select(label: str, options: list[str], current_val: str, key: str, max_items: int = 12) -> str:
    """Compact dropdown with top choices + Custom text input fallback."""
    opts = list(dict.fromkeys(options[:max_items]))
    if current_val and current_val not in opts:
        opts.insert(0, current_val)
    opts.append("Custom...")
    idx = opts.index(current_val) if current_val in opts else 0
    choice = st.selectbox(label, opts, index=idx, key=f"{key}_sel")
    if choice == "Custom...":
        return st.text_input(f"Custom {label}", value=current_val, key=f"{key}_txt")
    return choice


def infer_ions_from_formula(formula: str) -> tuple[str, str, str] | None:
    """Derive A/B/C site ion strings cleanly from a formula so standard edits stay consistent."""
    tokens = [k.replace("elem_", "") for k in parse_chemical_formula(formula).keys()]
    if not tokens:
        return None
    a_candidates = [t for t in tokens if t in {"Cs", "FA", "MA", "Rb", "K"}]
    b_candidates = [t for t in tokens if t in {"Pb", "Sn", "Bi", "Ge"}]
    c_candidates = [t for t in tokens if t in {"I", "Br", "Cl"}]
    if a_candidates and b_candidates and c_candidates:
        return "; ".join(a_candidates), "; ".join(b_candidates), "; ".join(c_candidates)
    return None


def make_pce_gauge(pce_val: float, low_ci: float, high_ci: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(pce_val, 2),
            number={"suffix": "%", "font": {"size": 42, "color": "#F59E0B"}},
            title={"text": f"Predicted Efficiency (95% CI: {max(0.0, low_ci):.1f}% – {high_ci:.1f}%)", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 28], "tickcolor": "#94A3B8"},
                "bar": {"color": "#F59E0B"},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 10], "color": "#1E293B"},
                    {"range": [10, 18], "color": "#263549"},
                    {"range": [18, 28], "color": "#1F3A3D"},
                ],
                "threshold": {
                    "line": {"color": "#38BDF8", "width": 3},
                    "thickness": 0.75,
                    "value": pce_val,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=230,
        margin=dict(l=25, r=25, t=45, b=10),
    )
    return fig


def main():
    if not check_artifacts_exist():
        st.error("Model artifacts not found! Run `python train_model.py` first.")
        st.stop()

    models = load_models()
    meta = load_metadata()
    defaults = meta["defaults"]
    cat_options = meta["cat_options"]
    presets = meta.get("presets", {})
    best_m = sorted(meta["model_metrics"], key=lambda x: x["RMSE"])[0]

    if "active_inputs" not in st.session_state:
        st.session_state["active_inputs"] = dict(defaults)
        st.session_state["active_preset_name"] = "Standard MAPbI (Default)"
        st.session_state["actual_pce_ref"] = None
        st.session_state["preset_version"] = 0

    ver = st.session_state["preset_version"]

    # Clean Top Header
    h1, h2 = st.columns([3, 2])
    with h1:
        st.title("☀️ Solar Cell Performance Studio")
        st.caption("Interactive Perovskite Solar Cell Predictor • Powered by Machine Learning")
    with h2:
        k1, k2, k3 = st.columns(3)
        k1.metric("Dataset", f"{meta['usable_rows']:,} cells")
        k2.metric("Best Model", best_m["Model"])
        k3.metric("Test R²", f"{best_m['R2']:.2f}")

    tab1, tab2, tab3 = st.tabs(
        [
            "⚡ Predict & Simulate",
            "📊 Data & Clusters",
            "🧠 Model & Anomalies",
        ]
    )

    # =========================================================================
    # TAB 1: SIMPLE, LIVE TWO-COLUMN PREDICTOR
    # =========================================================================
    with tab1:
        # Quick 1-click preset bar
        st.markdown("**Quick Examples** *(click any preset to auto-fill and simulate)*")
        p_cols = st.columns(len(presets) + 1)
        with p_cols[0]:
            if st.button("Standard MAPbI", width="stretch"):
                st.session_state["active_inputs"] = dict(defaults)
                st.session_state["active_preset_name"] = "Standard MAPbI (Default)"
                st.session_state["actual_pce_ref"] = None
                st.session_state["preset_version"] = ver + 1
                st.rerun()
        for idx, pname in enumerate(presets.keys(), start=1):
            with p_cols[idx]:
                if st.button(pname, width="stretch"):
                    st.session_state["active_inputs"] = {k: v for k, v in presets[pname].items() if k != "_actual_PCE"}
                    st.session_state["active_preset_name"] = pname
                    st.session_state["actual_pce_ref"] = presets[pname].get("_actual_PCE")
                    st.session_state["preset_version"] = ver + 1
                    st.rerun()

        inp = st.session_state["active_inputs"]
        user_values = dict(inp)

        left_col, right_col = st.columns([1.0, 1.25], gap="large")

        # --- LEFT: CLEAN CORE CONTROLS ---
        with left_col:
            with st.container(border=True):
                st.subheader("1. Design Your Solar Cell")
                st.caption(f"Active preset: **{st.session_state['active_preset_name']}**")

                arch_opts = ["nip", "pin"]
                curr_arch = str(inp.get("Cell_architecture", "nip"))
                if curr_arch not in arch_opts:
                    arch_opts.append(curr_arch)
                user_values["Cell_architecture"] = st.radio(
                    "Cell Architecture",
                    arch_opts,
                    index=arch_opts.index(curr_arch),
                    horizontal=True,
                    help="n-i-p (conventional) or p-i-n (inverted) stack order.",
                    key=f"arch_{ver}",
                )

                user_values["Perovskite_composition_short_form"] = clean_select(
                    "Perovskite Absorber Formula",
                    cat_options.get("Perovskite_composition_short_form", ["MAPbI"]),
                    str(inp.get("Perovskite_composition_short_form", "MAPbI")),
                    f"formula_{ver}",
                    max_items=10,
                )

                # Keep A/B/C site ions aligned when user picks a different formula
                if user_values["Perovskite_composition_short_form"] != str(inp.get("Perovskite_composition_short_form", "")):
                    inferred = infer_ions_from_formula(user_values["Perovskite_composition_short_form"])
                    if inferred:
                        user_values["Perovskite_composition_a_ions"], user_values["Perovskite_composition_b_ions"], user_values["Perovskite_composition_c_ions"] = inferred

                c_etl, c_htl = st.columns(2)
                with c_etl:
                    user_values["ETL_stack_sequence"] = clean_select(
                        "Electron Transport (ETL)",
                        cat_options.get("ETL_stack_sequence", ["TiO2-c | TiO2-mp"]),
                        str(inp.get("ETL_stack_sequence", "TiO2-c | TiO2-mp")),
                        f"etl_{ver}",
                        max_items=10,
                    )
                with c_htl:
                    user_values["HTL_stack_sequence"] = clean_select(
                        "Hole Transport (HTL)",
                        cat_options.get("HTL_stack_sequence", ["Spiro-MeOTAD"]),
                        str(inp.get("HTL_stack_sequence", "Spiro-MeOTAD")),
                        f"htl_{ver}",
                        max_items=10,
                    )

                c_bc, c_solv = st.columns(2)
                with c_bc:
                    user_values["Backcontact_stack_sequence"] = clean_select(
                        "Back Contact Metal",
                        cat_options.get("Backcontact_stack_sequence", ["Au", "Ag", "Al", "Carbon"]),
                        str(inp.get("Backcontact_stack_sequence", "Au")),
                        f"bc_{ver}",
                        max_items=8,
                    )
                with c_solv:
                    user_values["Perovskite_deposition_solvents"] = clean_select(
                        "Deposition Solvent",
                        cat_options.get("Perovskite_deposition_solvents", ["DMF; DMSO"]),
                        str(inp.get("Perovskite_deposition_solvents", "DMF; DMSO")),
                        f"solv_{ver}",
                        max_items=8,
                    )

                user_values["Perovskite_thickness"] = float(
                    st.slider(
                        "Perovskite Thickness (nm)",
                        min_value=100,
                        max_value=1200,
                        value=int(safe_float(inp.get("Perovskite_thickness"), 350.0, 100.0, 1200.0)),
                        step=25,
                        key=f"thick_{ver}",
                    )
                )

                user_values["Perovskite_deposition_thermal_annealing_temperature"] = float(
                    st.slider(
                        "Annealing Temperature (°C)",
                        min_value=25,
                        max_value=220,
                        value=int(safe_float(inp.get("Perovskite_deposition_thermal_annealing_temperature"), 100.0, 25.0, 220.0)),
                        step=5,
                        key=f"temp_{ver}",
                    )
                )

                with st.expander("⚙️ Advanced Process Settings (Optional)", expanded=False):
                    adv1, adv2 = st.columns(2)
                    with adv1:
                        user_values["Substrate_stack_sequence"] = clean_select(
                            "Substrate",
                            cat_options.get("Substrate_stack_sequence", ["SLG | FTO"]),
                            str(inp.get("Substrate_stack_sequence", "SLG | FTO")),
                            f"sub_{ver}",
                            max_items=8,
                        )
                        user_values["Perovskite_deposition_procedure"] = clean_select(
                            "Deposition Method",
                            cat_options.get("Perovskite_deposition_procedure", ["Spin-coating"]),
                            str(inp.get("Perovskite_deposition_procedure", "Spin-coating")),
                            f"pdep_{ver}",
                            max_items=8,
                        )
                        user_values["Perovskite_deposition_thermal_annealing_time"] = float(
                            st.number_input(
                                "Annealing Time (min)",
                                min_value=0.0,
                                max_value=240.0,
                                value=safe_float(inp.get("Perovskite_deposition_thermal_annealing_time"), 15.0, 0.0, 240.0),
                                step=5.0,
                                key=f"atime_{ver}",
                            )
                        )
                    with adv2:
                        user_values["Perovskite_deposition_quenching_induced_crystallisation"] = st.selectbox(
                            "Anti-Solvent Quenching",
                            ["FALSE", "TRUE"],
                            index=1 if str(inp.get("Perovskite_deposition_quenching_induced_crystallisation", "FALSE")).upper() == "TRUE" else 0,
                            key=f"quench_{ver}",
                        )
                        user_values["Encapsulation"] = st.selectbox(
                            "Encapsulated",
                            ["FALSE", "TRUE"],
                            index=1 if str(inp.get("Encapsulation", "FALSE")).upper() == "TRUE" else 0,
                            key=f"enc_{ver}",
                        )
                        user_values["Perovskite_additives_compounds"] = clean_select(
                            "Additive",
                            cat_options.get("Perovskite_additives_compounds", ["Unknown"]),
                            str(inp.get("Perovskite_additives_compounds", "Unknown")),
                            f"add_{ver}",
                            max_items=8,
                        )

                # Always keep Cell_stack_sequence synced cleanly with chosen layers
                user_values["Cell_stack_sequence"] = (
                    f"{user_values.get('Substrate_stack_sequence', 'SLG | FTO')} | "
                    f"{user_values['ETL_stack_sequence']} | Perovskite | "
                    f"{user_values['HTL_stack_sequence']} | "
                    f"{user_values['Backcontact_stack_sequence']}"
                )

        # --- RIGHT: LIVE INSTANT PREDICTION & WHAT-IF CURVE ---
        with right_col:
            raw_row = {col: user_values.get(col, defaults.get(col, "Unknown")) for col in BASE_FEATURE_COLS}
            raw_df = pd.DataFrame([raw_row])
            X_input, _, _ = prepare_features(raw_df, numeric_cols=meta["numeric_cols"], elem_cols=meta["elem_cols"])

            pce_pred = float(models["pce"].predict(X_input)[0])
            voc_pred, jsc_pred, ff_pred, _ = [float(v) for v in models["multi"].predict(X_input)[0]]
            q_low = float(models["q_low"].predict(X_input)[0])
            q_high = float(models["q_high"].predict(X_input)[0])
            low_ci = min(q_low, q_high, pce_pred)
            high_ci = max(q_low, q_high, pce_pred)

            anom_flag = int(models["anomaly"]["iso"].predict(models["anomaly"]["preprocessor"].transform(X_input))[0])
            cl_enc = models["cluster"]["preprocessor"].transform(X_input)
            if hasattr(cl_enc, "toarray"):
                cl_enc = cl_enc.toarray()
            cluster_id = int(models["cluster"]["kmeans"].predict(models["cluster"]["pca"].transform(cl_enc))[0])

            with st.container(border=True):
                st.subheader("2. Live Predicted Performance")
                if st.session_state.get("actual_pce_ref") is not None:
                    st.caption(f"Lab reference PCE for this preset: **{st.session_state['actual_pce_ref']}%**")

                st.plotly_chart(make_pce_gauge(pce_pred, low_ci, high_ci), width="stretch")

                j1, j2, j3 = st.columns(3)
                j1.markdown(
                    f'<div class="jv-card"><div class="jv-label">Open-Circuit Voltage (Voc)</div>'
                    f'<div class="jv-value">{voc_pred:.2f} <span class="jv-unit">V</span></div></div>',
                    unsafe_allow_html=True,
                )
                j2.markdown(
                    f'<div class="jv-card"><div class="jv-label">Current Density (Jsc)</div>'
                    f'<div class="jv-value">{jsc_pred:.1f} <span class="jv-unit">mA/cm²</span></div></div>',
                    unsafe_allow_html=True,
                )
                j3.markdown(
                    f'<div class="jv-card"><div class="jv-label">Fill Factor (FF)</div>'
                    f'<div class="jv-value">{ff_pred:.2f}</div></div>',
                    unsafe_allow_html=True,
                )

                st.write("")
                s1, s2 = st.columns(2)
                with s1:
                    if anom_flag == -1:
                        st.warning("**Unusual Combination** — Outside common training patterns; higher uncertainty.")
                    else:
                        st.success("**Reliable Pattern** — Matches typical experimental device records.")
                with s2:
                    cl_info = next((c for c in meta["cluster_stats"] if c["Cluster"] == cluster_id), None)
                    if cl_info:
                        st.info(f"**Material Family: Cluster {cluster_id}** (Avg PCE: {cl_info['mean']}%)")

                # Interactive What-If Temperature Sweep
                temps = [60, 80, 100, 120, 140, 160, 180]
                sweep_rows = []
                for t in temps:
                    r = dict(raw_row)
                    r["Perovskite_deposition_thermal_annealing_temperature"] = float(t)
                    sweep_rows.append(r)
                X_sweep, _, _ = prepare_features(
                    pd.DataFrame(sweep_rows),
                    numeric_cols=meta["numeric_cols"],
                    elem_cols=meta["elem_cols"],
                )
                sweep_preds = models["pce"].predict(X_sweep)
                sweep_df = pd.DataFrame({"Annealing Temp (°C)": temps, "Predicted PCE (%)": sweep_preds})

                fig_sweep = px.line(
                    sweep_df,
                    x="Annealing Temp (°C)",
                    y="Predicted PCE (%)",
                    markers=True,
                    title="What-If Simulator: Effect of Annealing Temperature",
                )
                fig_sweep.add_vline(
                    x=user_values["Perovskite_deposition_thermal_annealing_temperature"],
                    line_dash="dash",
                    line_color="#F59E0B",
                    annotation_text="Current",
                )
                fig_sweep.update_traces(line_color="#38BDF8")
                fig_sweep.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=240,
                    margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_sweep, width="stretch")

    # =========================================================================
    # TAB 2: DATASET & CLUSTERING
    # =========================================================================
    with tab2:
        eda_df = load_csv_artifact("eda_sample.csv")
        cluster_df = load_csv_artifact("cluster_sample.csv")

        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                eda_df,
                x="PCE",
                nbins=30,
                title="Measured Solar Cell PCE Distribution",
                color_discrete_sequence=["#F59E0B"],
            )
            fig_hist.update_layout(template="plotly_dark", xaxis_title="PCE (%)", yaxis_title="Cells")
            st.plotly_chart(fig_hist, width="stretch")

        with c2:
            cluster_df["Cluster_Label"] = "Cluster " + cluster_df["Cluster"].astype(str)
            fig_pca = px.scatter(
                cluster_df,
                x="PC1",
                y="PC2",
                color="Cluster_Label",
                hover_data=["Composition", "Architecture", "HTL", "PCE"],
                title="Perovskite Composition Clusters (PCA + K-Means)",
                opacity=0.7,
            )
            fig_pca.update_layout(template="plotly_dark")
            st.plotly_chart(fig_pca, width="stretch")

        st.subheader("Cluster Performance Summary")
        st.dataframe(pd.DataFrame(meta["cluster_stats"]), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 3: MODEL PERFORMANCE & ANOMALY EXPLORER
    # =========================================================================
    with tab3:
        m1, m2 = st.columns(2)
        with m1:
            st.subheader("Model Accuracy Comparison")
            metrics_df = pd.DataFrame(meta["model_metrics"])
            st.dataframe(metrics_df, width="stretch", hide_index=True)

            st.subheader("Multi-Output J-V Performance")
            st.dataframe(pd.DataFrame(meta["multi_metrics"]), width="stretch", hide_index=True)

        with m2:
            st.subheader("Top 12 Factors Driving Efficiency")
            imp_df = pd.DataFrame(meta["top_importances"][:12]).sort_values("importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="solar",
            )
            fig_imp.update_layout(template="plotly_dark", height=360, coloraxis_showscale=False, margin=dict(t=10))
            st.plotly_chart(fig_imp, width="stretch")

        st.divider()
        st.subheader("Anomaly Explorer (Unusual Cells Flagged by Isolation Forest)")
        anom_table = load_csv_artifact("flagged_anomalies.csv")
        f1, f2 = st.columns([1, 2])
        with f1:
            arch_filter = st.multiselect(
                "Filter by Architecture",
                options=sorted(anom_table["Cell_architecture"].dropna().unique().tolist()),
                default=sorted(anom_table["Cell_architecture"].dropna().unique().tolist()),
            )
        with f2:
            min_pce = st.slider("Minimum PCE (%)", 0.0, float(anom_table["JV_default_PCE"].max()), 0.0, 1.0)

        filtered_anom = anom_table[
            (anom_table["Cell_architecture"].isin(arch_filter)) & (anom_table["JV_default_PCE"] >= min_pce)
        ]
        st.dataframe(filtered_anom, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
