import streamlit as st
import pandas as pd
import pickle
import numpy as np
import json
import os
import importlib.util

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "models", "model.pkl")
LIFT_PATH  = os.path.join(BASE_DIR, "artifacts", "reports", "lift.json")
PREP_PATH  = os.path.join(BASE_DIR, "artifacts", "preprocessors", "preprocessors.pkl")


def _load_config():
    spec = importlib.util.spec_from_file_location(
        "config", os.path.join(BASE_DIR, "src", "utils", "config.py"))
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


st.set_page_config(page_title="Model Prototype", layout="wide",
                   page_icon="🤖", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d1117; }
[data-testid="stSidebar"] { background: #0a1628; border-right: 1px solid #1e2a3a; }
.stTabs [data-baseweb="tab-list"] { background: transparent; gap: 8px; }
.stTabs [data-baseweb="tab"] { color: #90a4ae; font-size: 15px; padding: 10px 24px; border-radius: 6px; }
.stTabs [aria-selected="true"] { color: #64b5f6 !important; background: rgba(100,181,246,0.08); }
.stButton > button { background: #1565c0; color: white; border: none;
    border-radius: 6px; padding: 10px; width: 100%; font-size: 15px; font-weight: 600; }
.stButton > button:hover { background: #1976d2; }
div[data-testid="metric-container"] { background: rgba(255,255,255,0.04);
    border-radius: 8px; padding: 12px 16px; border: 1px solid #1e2a3a; }
label { color: #90a4ae !important; }
.stNumberInput input, .stTextInput input { background: #1a1f2e !important;
    border: 1px solid #263050 !important; color: #e0e0e0 !important; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_lift():
    try:
        with open(LIFT_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_resource
def load_preprocessors():
    try:
        with open(PREP_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Run `python main.py` first.")
    st.stop()

lift = load_lift()
prep = load_preprocessors()
cfg  = _load_config()

NUMERIC_FEATURES     = getattr(cfg, "NUMERIC_FEATURES", [])
CATEGORICAL_FEATURES = getattr(cfg, "CATEGORICAL_FEATURES", [])
PROBLEM_TYPE         = getattr(cfg, "PROBLEM_TYPE", "binary_classification")
TARGET_COL           = getattr(cfg, "TARGET_COL", "target")
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Feature importance
importances = {}
if hasattr(model, "feature_importances_") and ALL_FEATURES:
    raw = model.feature_importances_
    if len(raw) == len(ALL_FEATURES):
        total = sum(raw) or 1
        importances = {
            k: float(v / total)
            for k, v in sorted(zip(ALL_FEATURES, raw), key=lambda x: x[1], reverse=True)
        }


def preprocess(df):
    df = df.copy()
    scaler   = prep.get("scaler")
    num_cols = prep.get("num_cols", [])
    encoders = prep.get("encoders", {})
    if scaler and num_cols:
        present = [c for c in num_cols if c in df.columns]
        if present:
            df[present] = df[present].astype(float)
            df[present] = scaler.transform(df[present])
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str).map(
                lambda v, le=le: int(le.transform([v])[0]) if v in le.classes_ else -1
            )
    expected = [c for c in ALL_FEATURES if c in df.columns]
    return df[expected] if expected else df.select_dtypes(include="number")


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤖 Model Card")
    st.caption(f"**Target:** `{TARGET_COL}`")
    st.caption(f"**Type:** {PROBLEM_TYPE.replace('_', ' ').title()}")
    st.divider()

    if lift:
        c1, c2 = st.columns(2)
        c1.metric("AUC",  f"{lift.get('auc',  0):.3f}")
        c2.metric("KS",   f"{lift.get('ks',   0):.3f}")
        st.metric("Gini", f"{lift.get('gini', 0):.3f}")
        st.divider()

    if importances:
        st.markdown("**Feature importance**")
        max_imp = max(importances.values()) or 1
        for feat, imp in list(importances.items())[:8]:
            bar_w = int((imp / max_imp) * 100)
            st.markdown(
                f"<div style='margin:6px 0'>"
                f"<span style='font-size:12px;color:#90a4ae'>{feat}</span>"
                f"<div style='background:#1e2a3a;border-radius:3px;height:6px;margin-top:3px'>"
                f"<div style='background:#64b5f6;width:{bar_w}%;height:6px;border-radius:3px'></div>"
                f"</div><span style='font-size:11px;color:#546e7a'>{imp*100:.1f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ── MAIN ──────────────────────────────────────────────────────────────────────
st.markdown("## Model Prototype")
st.caption(f"Dataset: `{getattr(cfg, 'DATA_PATH', 'data/dataset.csv')}`  ·  {PROBLEM_TYPE.replace('_',' ').title()}")

tab_single, tab_batch = st.tabs(["  Single Prediction  ", "  Batch Scoring  "])


# ── TAB 1: SINGLE PREDICTION ─────────────────────────────────────────────────
with tab_single:
    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("#### Input values")
        with st.form("predict_form"):
            form_vals = {}
            for col in NUMERIC_FEATURES:
                form_vals[col] = st.number_input(col, value=0.0, format="%.4f")
            for col in CATEGORICAL_FEATURES:
                form_vals[col] = st.text_input(col, value="",
                    help="Enter value exactly as in training data")
            submitted = st.form_submit_button("▶  Predict", use_container_width=True)

    with col_result:
        if submitted:
            st.markdown("#### Result")
            try:
                input_df = pd.DataFrame([form_vals])
                X_input  = preprocess(input_df)

                if PROBLEM_TYPE == "kmeans_clustering":
                    cluster_id = int(model.predict(X_input)[0])
                    st.markdown(
                        f"<div style='background:rgba(100,181,246,0.1);border-left:4px solid #64b5f6;"
                        f"padding:24px 28px;border-radius:8px;margin-top:8px'>"
                        f"<div style='font-size:12px;color:#90a4ae;letter-spacing:2px'>SEGMENT ASSIGNED</div>"
                        f"<div style='font-size:52px;font-weight:700;color:#64b5f6;margin:8px 0'>Cluster {cluster_id}</div>"
                        f"<div style='font-size:14px;color:#90a4ae'>Distinct group based on input features</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                elif PROBLEM_TYPE == "regression":
                    pred_val = float(model.predict(X_input)[0])
                    st.markdown(
                        f"<div style='background:rgba(105,240,174,0.1);border-left:4px solid #69f0ae;"
                        f"padding:24px 28px;border-radius:8px;margin-top:8px'>"
                        f"<div style='font-size:12px;color:#90a4ae;letter-spacing:2px'>PREDICTED VALUE</div>"
                        f"<div style='font-size:52px;font-weight:700;color:#69f0ae;margin:8px 0'>{pred_val:.4f}</div>"
                        f"<div style='font-size:14px;color:#90a4ae'>Predicted {TARGET_COL}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                else:  # classification
                    proba_arr = model.predict_proba(X_input)[0]
                    pred      = model.predict(X_input)[0]
                    pos_proba = float(proba_arr[1]) if len(proba_arr) > 1 else float(max(proba_arr))

                    color = "#69f0ae" if pos_proba < 0.33 else "#ffb74d" if pos_proba < 0.66 else "#ef5350"
                    label = "LOW" if pos_proba < 0.33 else "MEDIUM" if pos_proba < 0.66 else "HIGH"

                    try:
                        import plotly.graph_objects as go
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=round(pos_proba * 100, 1),
                            number={"suffix": "%", "font": {"size": 52, "color": "white"}},
                            gauge={
                                "axis": {"range": [0, 100], "tickcolor": "#546e7a",
                                         "tickfont": {"color": "#546e7a"}},
                                "bar":  {"color": color, "thickness": 0.25},
                                "bgcolor": "#1a1f2e",
                                "borderwidth": 0,
                                "steps": [
                                    {"range": [0,   33], "color": "#0d2818"},
                                    {"range": [33,  66], "color": "#2d1f00"},
                                    {"range": [66, 100], "color": "#2d0d0d"},
                                ],
                            },
                        ))
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font={"color": "white"}, height=260,
                            margin=dict(l=20, r=20, t=40, b=0),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except ImportError:
                        st.progress(pos_proba)
                        st.metric("Probability", f"{pos_proba*100:.1f}%")

                    st.markdown(
                        f"<div style='background:rgba(255,255,255,0.05);border-left:4px solid {color};"
                        f"padding:14px 20px;border-radius:6px;text-align:center;margin-top:8px'>"
                        f"<div style='font-size:12px;color:#90a4ae;letter-spacing:2px'>{label} PRIORITY</div>"
                        f"<div style='font-size:22px;font-weight:600;color:{color};margin-top:6px'>"
                        f"Prediction: {pred}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    deciles = lift.get("deciles", [])
                    if deciles:
                        dec_idx = min(int((1 - pos_proba) * len(deciles)), len(deciles) - 1)
                        d = deciles[dec_idx]
                        st.caption(
                            f"At this score level: decile {d['decile']} — "
                            f"captures {d['capture_rate']*100:.0f}% of actual events "
                            f"({d['lift']:.1f}x lift vs random)."
                        )

            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.info("Check that categorical values match training data exactly.")
        else:
            st.markdown(
                "<div style='height:240px;display:flex;align-items:center;justify-content:center;"
                "color:#546e7a;font-size:15px;border:1px dashed #1e2a3a;border-radius:8px'>"
                "Fill in the form and click Predict</div>",
                unsafe_allow_html=True,
            )

    if submitted and importances:
        st.divider()
        st.markdown("#### Top features in this model")
        driver_cols = st.columns(min(3, len(importances)))
        for i, (feat, imp) in enumerate(list(importances.items())[:3]):
            val = form_vals.get(feat, "N/A")
            driver_cols[i].markdown(
                f"<div style='background:rgba(255,255,255,0.04);border-radius:8px;"
                f"padding:16px;border:1px solid #1e2a3a'>"
                f"<div style='font-size:11px;color:#546e7a;letter-spacing:1px'>#{i+1} FEATURE</div>"
                f"<div style='font-size:17px;font-weight:600;color:#e0e0e0;margin:6px 0'>{feat}</div>"
                f"<div style='font-size:13px;color:#90a4ae'>Input: <b style='color:#cfd8dc'>{val}</b></div>"
                f"<div style='font-size:13px;color:#64b5f6;margin-top:4px'>Weight: {imp*100:.1f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ── TAB 2: BATCH SCORING ─────────────────────────────────────────────────────
with tab_batch:
    st.markdown("#### Score multiple rows at once")
    st.caption("Upload a CSV with the same feature columns as training data.")
    uploaded = st.file_uploader("Choose a CSV", type="csv", label_visibility="collapsed")

    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            X_b   = preprocess(df_up.copy())

            if PROBLEM_TYPE in ("binary_classification", "multiclass_classification"):
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(X_b)
                    df_up["prediction_score"] = (
                        scores[:, 1] if scores.shape[1] == 2 else scores.max(axis=1)
                    )
                df_up["prediction"] = model.predict(X_b)
                df_up = df_up.sort_values("prediction_score", ascending=False)
            elif PROBLEM_TYPE == "regression":
                df_up["predicted_value"] = model.predict(X_b)
            elif PROBLEM_TYPE == "kmeans_clustering":
                df_up["cluster"] = model.predict(X_b)

            st.success(f"Scored {len(df_up):,} rows.")
            st.dataframe(df_up.head(50), use_container_width=True)

            st.download_button(
                "⬇  Download scored CSV",
                data=df_up.to_csv(index=False).encode("utf-8"),
                file_name="scored_output.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Scoring failed: {e}")

st.divider()
st.caption(
    "Run locally: `streamlit run streamlit_app.py`  ·  "
    "Deploy free: [share.streamlit.io](https://share.streamlit.io)"
)
