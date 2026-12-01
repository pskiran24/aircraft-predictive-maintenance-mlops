
import math
import requests
import pandas as pd
import streamlit as st

# =========================================================
# CONFIGURATION
# =========================================================

API_URL = "https://nasa-cmapss-api.onrender.com"
PREDICT_URL = f"{API_URL}/predict"
HEALTH_URL = f"{API_URL}/health"

FEATURES = [
    "cycle", "setting_1", "setting_2",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]

DEFAULT_VALUES = {
    "cycle": 1,
    "setting_1": -0.0007,
    "setting_2": -0.0004,
    "sensor_2": 641.82,
    "sensor_3": 1589.7,
    "sensor_4": 1400.6,
    "sensor_6": 21.61,
    "sensor_7": 554.36,
    "sensor_8": 2388.06,
    "sensor_9": 9046.19,
    "sensor_11": 47.47,
    "sensor_12": 521.66,
    "sensor_13": 2388.02,
    "sensor_14": 8138.62,
    "sensor_15": 8.4195,
    "sensor_17": 392.0,
    "sensor_20": 39.06,
    "sensor_21": 23.419
}

st.set_page_config(
    page_title="AeroPredict | Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #101d35;
}

[data-testid="stSidebar"] * {
    color: #e8efff;
}

[data-testid="stSidebar"] hr {
    border-color: #34445f;
}

.hero {
    background: linear-gradient(120deg, #101d35 0%, #173d70 65%, #1767a5 100%);
    padding: 32px 36px;
    border-radius: 18px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(16, 29, 53, 0.12);
}

.hero h1 {
    color: white;
    font-size: 31px;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.8px;
}

.hero p {
    color: #d1e2f8;
    font-size: 14px;
    margin: 8px 0 0 0;
}

.eyebrow {
    color: #8fc8ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.section-heading {
    color: #142744;
    font-size: 19px;
    font-weight: 750;
    margin: 12px 0 5px 0;
}

.section-subtitle {
    color: #718096;
    font-size: 13px;
    margin-bottom: 18px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5ebf3;
    padding: 18px 20px;
    border-radius: 13px;
    box-shadow: 0 3px 12px rgba(20, 39, 68, 0.035);
}

div[data-testid="stMetricLabel"] {
    color: #687991;
    font-size: 12px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #142744;
    font-weight: 800;
}

div[data-testid="stTabs"] button {
    font-weight: 650;
    font-size: 14px;
}

div[data-testid="stForm"] {
    background: white;
    border: 1px solid #e5ebf3;
    padding: 22px;
    border-radius: 14px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
}

.stButton > button {
    background: #1767a5;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 0.65rem 1rem;
    min-height: 44px;
}

.stButton > button:hover {
    background: #104c80;
    color: white;
    border: none;
}

.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 650;
}

.status-pill {
    display: inline-block;
    background: #e5f7ee;
    color: #137347;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}

.info-strip {
    background: #eaf2fc;
    border-left: 4px solid #2878bd;
    padding: 13px 17px;
    border-radius: 7px;
    color: #294769;
    font-size: 13px;
    margin: 15px 0;
}

.footer {
    text-align: center;
    color: #8492a6;
    font-size: 12px;
    padding: 22px 0 5px 0;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def check_api():
    try:
        response = requests.get(HEALTH_URL, timeout=12)
        return response.ok
    except requests.RequestException:
        return False


def call_prediction(payload):
    response = requests.post(
        PREDICT_URL,
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    return response.json()


def show_prediction_metrics(result):
    st.markdown("### Prediction Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("ENGINE ID", result["unit_id"])
    c2.metric("CURRENT CYCLE", result["cycle"])
    c3.metric(
        "PREDICTED RUL",
        f'{result["predicted_RUL"]:.2f} cycles'
    )

    rul = max(0, float(result["predicted_RUL"]))

    st.markdown("#### Remaining Useful Life Indicator")
    st.progress(min(rul / 300, 1.0))
    st.caption(
        f"Estimated remaining useful life: {rul:.2f} cycles. "
        "The progress bar is a visual indicator, scaled to 300 cycles."
    )


def validate_dataframe(df):
    required = ["unit_id"] + FEATURES

    missing = [col for col in required if col not in df.columns]

    if missing:
        return f"Missing columns: {', '.join(missing)}"

    if df.empty:
        return "The uploaded CSV is empty."

    if not all(
        pd.api.types.is_numeric_dtype(df[col])
        for col in required
    ):
        return "All required columns must be numeric."

    if df[required].isna().any().any():
        return "Missing values found in the uploaded data."

    for col in required:
        if not df[col].map(lambda x: math.isfinite(float(x))).all():
            return f"Infinite values found in {col}."

    if (df["unit_id"] < 1).any():
        return "Engine IDs must be at least 1."

    if (df["cycle"] < 1).any():
        return "Cycle values must be at least 1."

    if not (df["unit_id"] % 1 == 0).all():
        return "Engine IDs must be integers."

    if not (df["cycle"] % 1 == 0).all():
        return "Cycle values must be integers."

    return None


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ✈️ AeroPredict")
    st.caption("AIRCRAFT HEALTH MONITORING")

    st.divider()

    st.markdown("### Project Overview")
    st.write(
        "Machine learning-based predictive maintenance "
        "for aircraft turbofan engines using NASA C-MAPSS."
    )

    st.divider()

    st.markdown("### Model Architecture")

    st.markdown("""
    **Dataset**

    NASA C-MAPSS FD001

    **Algorithm**

    XGBoost Regressor

    **Backend**

    FastAPI

    **Frontend**

    Streamlit

    **Deployment**

    Render
    """)

    st.divider()

    st.markdown("### System Status")

    if check_api():
        st.success("API ONLINE")
    else:
        st.error("API UNAVAILABLE")

    st.caption("Cloud inference service")


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">AEROSPACE INTELLIGENCE PLATFORM</div>
    <h1>Aircraft Predictive Maintenance</h1>
    <p>
        Remaining Useful Life estimation for turbofan engines
        powered by machine learning.
    </p>
</div>
""", unsafe_allow_html=True)

# Header information
left, right = st.columns([3, 1])

with left:
    st.markdown(
        '<span class="status-pill">● NASA C-MAPSS FD001</span>',
        unsafe_allow_html=True
    )

with right:
    if check_api():
        st.success("Cloud API Connected", icon="🟢")
    else:
        st.warning("API Connection Issue", icon="⚠️")

st.write("")


# =========================================================
# TABS
# =========================================================

single_tab, batch_tab, about_tab = st.tabs([
    "✈️  Single Engine Analysis",
    "📊  Batch Analytics",
    "ℹ️  About"
])


# =========================================================
# SINGLE ENGINE
# =========================================================

with single_tab:

    st.markdown(
        '<div class="section-heading">Engine Health Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Enter operating conditions and sensor measurements '
        'to estimate remaining useful life.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("#### 01  Engine Information")

        c1, c2 = st.columns(2)

        with c1:
            unit_id = st.number_input(
                "Engine Identifier",
                min_value=1,
                value=1,
                step=1
            )

        with c2:
            cycle = st.number_input(
                "Operating Cycle",
                min_value=1,
                value=1,
                step=1
            )

        st.divider()

        st.markdown("#### 02  Operating Conditions")

        c1, c2 = st.columns(2)

        with c1:
            setting_1 = st.number_input(
                "Setting 1",
                value=DEFAULT_VALUES["setting_1"],
                format="%.6f"
            )

        with c2:
            setting_2 = st.number_input(
                "Setting 2",
                value=DEFAULT_VALUES["setting_2"],
                format="%.6f"
            )

        st.divider()

        st.markdown("#### 03  Engine Sensor Measurements")

        sensor_values = {}

        sensor_columns = st.columns(3)

        for index, feature in enumerate(FEATURES[3:]):
            with sensor_columns[index % 3]:
                sensor_values[feature] = st.number_input(
                    feature,
                    value=float(DEFAULT_VALUES[feature]),
                    format="%.5f",
                    key=f"single_{feature}"
                )

        st.write("")

        predict_clicked = st.button(
            "⚡  Estimate Remaining Useful Life",
            type="primary",
            use_container_width=True
        )

    if predict_clicked:

        payload = {
            "unit_id": int(unit_id),
            "cycle": int(cycle),
            "setting_1": float(setting_1),
            "setting_2": float(setting_2),
            **sensor_values
        }

        try:
            with st.spinner("Connecting to inference service..."):

                results = call_prediction([payload])

            if not results:
                st.error("The API returned no predictions.")
            else:
                result = results[0]

                st.success("Prediction generated successfully.")

                st.write("")

                show_prediction_metrics(result)

                st.session_state["last_prediction"] = result

        except requests.RequestException as error:
            st.error(f"Prediction service error: {error}")

        except (KeyError, ValueError, IndexError) as error:
            st.error(f"Unexpected API response: {error}")


# =========================================================
# BATCH ANALYTICS
# =========================================================

with batch_tab:

    st.markdown(
        '<div class="section-heading">Fleet-Level RUL Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Upload multiple engine records to generate batch predictions.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("#### Upload Engine Dataset")

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="CSV must contain unit_id and all 18 model features."
        )

        st.caption(
            "Required fields: unit_id, " + ", ".join(FEATURES)
        )

        if uploaded_file:

            try:
                df = pd.read_csv(uploaded_file)

                st.markdown("#### Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    f"Uploaded records: {len(df):,}"
                )

                validation_error = validate_dataframe(df)

                if validation_error:
                    st.error(validation_error)

                elif len(df) > 1000:
                    st.error(
                        "Maximum 1,000 records per request. "
                        "Split the CSV into smaller batches."
                    )

                else:

                    if st.button(
                        "⚡  Run Fleet Predictions",
                        type="primary",
                        use_container_width=True
                    ):

                        records = df[["unit_id"] + FEATURES].to_dict(
                            orient="records"
                        )

                        payload = []

                        for record in records:
                            payload.append({
                                "unit_id": int(record["unit_id"]),
                                "cycle": int(record["cycle"]),
                                **{
                                    feature: float(record[feature])
                                    for feature in FEATURES[1:]
                                }
                            })

                        try:
                            with st.spinner(
                                f"Analyzing {len(payload)} engine records..."
                            ):

                                results = call_prediction(payload)

                            results_df = pd.DataFrame(results)

                            st.session_state["batch_results"] = results_df

                            st.success(
                                f"Successfully processed "
                                f"{len(results_df)} engine records."
                            )

                        except requests.RequestException as error:
                            st.error(f"API request failed: {error}")

            except Exception as error:
                st.error(f"Unable to process CSV: {error}")

    if "batch_results" in st.session_state:

        results_df = st.session_state["batch_results"]

        st.write("")

        st.markdown("### Fleet Prediction Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric("ENGINES ANALYZED", len(results_df))

        c2.metric(
            "AVERAGE PREDICTED RUL",
            f'{results_df["predicted_RUL"].mean():.2f}'
        )

        c3.metric(
            "LOWEST PREDICTED RUL",
            f'{results_df["predicted_RUL"].min():.2f}'
        )

        st.markdown("### Prediction Results")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### RUL Distribution")

        chart_data = results_df.set_index("unit_id")[
            ["predicted_RUL"]
        ]

        st.bar_chart(chart_data)

        st.download_button(
            "⬇️  Download Prediction Report",
            data=results_df.to_csv(index=False),
            file_name="aircraft_rul_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# ABOUT
# =========================================================

with about_tab:

    st.markdown("## About AeroPredict")

    st.write(
        "AeroPredict is an end-to-end predictive maintenance "
        "application designed to estimate the remaining useful "
        "life of aircraft turbofan engines."
    )

    st.markdown("### Technology Stack")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        **Machine Learning**
        - NASA C-MAPSS FD001
        - XGBoost Regression
        - Feature Engineering
        - Model Evaluation
        """)

    with c2:
        st.markdown("""
        **Deployment & Engineering**
        - FastAPI REST API
        - Docker
        - Streamlit
        - Render Cloud Deployment
        - GitHub Actions CI
        """)

    st.markdown("### Model Evaluation")

    st.info(
        "The model was evaluated on the official FD001 test set. "
        "Validation metrics and official test metrics are maintained "
        "separately in the project evaluation workflow."
    )

    st.markdown("### Project Repository")

    st.markdown(
        "[View Source Code on GitHub](https://github.com/"
        "pskiran24/aircraft-predictive-maintenance-mlops)"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    AEROPREDICT &nbsp; | &nbsp; NASA C-MAPSS FD001
    <br>
    XGBoost • FastAPI • Docker • Streamlit
    <br>
    Predictive Maintenance Intelligence Platform
</div>
""", unsafe_allow_html=True)
