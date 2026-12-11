from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# -------------------------------------------------
# SmartFare: Airfare Estimation Dashboard
# -------------------------------------------------

st.set_page_config(
    page_title="SmartFare | Airfare Estimator",
    page_icon="✈️",
    layout="wide"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1250px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(128, 128, 128, 0.18);
        }
        .smartfare-subtitle {
            color: #9CA3AF;
            font-size: 0.95rem;
            margin-top: -0.6rem;
            margin-bottom: 1.5rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.16);
            padding: 1rem;
            border-radius: 12px;
        }
        div.stButton > button {
            border-radius: 9px;
            font-weight: 600;
            min-height: 2.7rem;
        }
        hr {
            margin: 1.8rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True
)

APP_FOLDER = Path(__file__).resolve().parent

# Find the actual project folder
possible_locations = [APP_FOLDER, Path.cwd()]

for folder in list(possible_locations):
    possible_locations.extend(folder.parents)

PROJECT_FOLDER = None

for folder in possible_locations:
    if (folder / "models").exists() and (folder / "dataset").exists():
        PROJECT_FOLDER = folder
        break

if PROJECT_FOLDER is None:
    st.error("Project folder containing models and dataset was not found.")
    st.write("App location:", APP_FOLDER)
    st.write("Current working directory:", Path.cwd())
    st.stop()

DATA_FOLDER = PROJECT_FOLDER / "dataset"
MODEL_FOLDER = PROJECT_FOLDER / "models"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

MODEL_PATH = MODEL_FOLDER / "best_fare_model.joblib"
METADATA_PATH = MODEL_FOLDER / "model_metadata.json"

CONFORMAL_MODEL_PATH = MODEL_FOLDER / "conformal_calibration_model.joblib"
CONFORMAL_PARAMS_PATH = MODEL_FOLDER / "conformal_parameters.json"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)
    return model, metadata


@st.cache_resource
def load_conformal_model():
    if CONFORMAL_MODEL_PATH.exists() and CONFORMAL_PARAMS_PATH.exists():
        conformal_model = joblib.load(CONFORMAL_MODEL_PATH)
        with open(CONFORMAL_PARAMS_PATH, "r") as file:
            parameters = json.load(file)
        return conformal_model, parameters
    return None, None


@st.cache_data
def load_data():
    path = DATA_FOLDER / "model_ready_fares.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("The trained model files are missing. Please run Notebook 04 first.")
    st.stop()

try:
    model, metadata = load_model()
except Exception as error:
    st.error("SmartFare could not load the trained model.")
    with st.expander("Technical details"):
        st.exception(error)
    st.stop()

try:
    data = load_data()
    if data is None:
        st.error("The model-ready dataset is missing. Please run Notebook 02 first.")
        st.stop()
except Exception as error:
    st.error("SmartFare could not load the dataset.")
    with st.expander("Technical details"):
        st.exception(error)
    st.stop()

try:
    conformal_model, conformal_parameters = load_conformal_model()
except Exception as error:
    conformal_model, conformal_parameters = None, None
    st.warning("Fare prediction is available, but the prediction interval could not be loaded.")
    with st.expander("Technical details"):
        st.exception(error)
    st.stop()


# Sidebar navigation
st.sidebar.title("✈️ SmartFare")
st.sidebar.caption("Airfare Estimation System")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Fare Estimator", "Explain My Fare", "Booking Insights", "Model Performance"]
)

st.markdown(
    '<div class="smartfare-subtitle">Airfare estimation powered by historical flight data · Not live airline prices</div>',
    unsafe_allow_html=True
)


def get_category_options(column):
    if data is not None and column in data.columns:
        values = data[column].dropna().unique().tolist()
        return sorted(values, key=str)
    return ["Not available"]


def create_flight_input():
    """Create input fields using the exact features saved during model training."""
    values = {}

    if data is None:
        st.error("dataset/model_ready_fares.csv is missing. Run Notebook 02 first.")
        return None

    numeric_features = metadata["numeric_features"]
    categorical_features = metadata["categorical_features"]

    left, right = st.columns(2)

    for index, feature in enumerate(metadata["features"]):
        column = left if index % 2 == 0 else right

        with column:
            if feature in categorical_features:
                options = get_category_options(feature)
                values[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options,
                    key=f"input_{feature}"
                )
            else:
                numeric_values = pd.to_numeric(data[feature], errors="coerce").dropna()

                if numeric_values.empty:
                    values[feature] = 0
                else:
                    minimum = float(numeric_values.min())
                    maximum = float(numeric_values.max())
                    default = float(numeric_values.median())

                    if minimum == maximum:
                        values[feature] = minimum
                    else:
                        values[feature] = st.number_input(
                            feature.replace("_", " "),
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            key=f"input_{feature}"
                        )

    return pd.DataFrame([values], columns=metadata["features"])


# -------------------------------------------------
# HOME
# -------------------------------------------------

if page == "Home":
    st.header("Welcome to SmartFare")
    st.markdown(
        "Estimate flight fares using patterns learned from historical flight records. "
        "Choose a section from the sidebar to get started."
    )

    first, second, third = st.columns(3)
    first.metric("Learning Type", "Supervised")
    second.metric("Problem Type", "Regression")
    third.metric("Selected Model", metadata.get("selected_model", "Not available"))

    st.subheader("How SmartFare works")
    st.markdown(
        """
        1. Enter your flight details.
        2. The saved preprocessing pipeline prepares the input.
        3. The trained regression model estimates the fare.
        4. If conformal calibration is available, SmartFare also displays an estimated range.
        """
    )

    st.info(
        "Project differentiator: booking-window analysis and uncertainty-aware "
        "fare estimates, in addition to ordinary fare prediction."
    )


# -------------------------------------------------
# FARE ESTIMATOR
# -------------------------------------------------

elif page == "Fare Estimator":
    st.header("Fare Estimator")
    st.caption("Enter the flight details to estimate a ticket fare.")
    st.subheader("Flight details")

    flight_input = create_flight_input()

    if flight_input is not None and st.button("Estimate Fare", type="primary"):
        try:
            fare = float(model.predict(flight_input)[0])

            st.subheader("Estimated Fare")
            st.metric("Predicted ticket price", f"₹{fare:,.2f}")

            if conformal_model is not None:
                q_hat = float(conformal_parameters["q_hat"])
                interval_prediction = float(conformal_model.predict(flight_input)[0])
                lower = max(0, interval_prediction - q_hat)
                upper = interval_prediction + q_hat
                coverage = conformal_parameters.get("nominal_coverage", 0.90)

                st.subheader("Estimated Fare Range")
                low_col, high_col = st.columns(2)
                low_col.metric("Lower estimate", f"₹{lower:,.2f}")
                high_col.metric("Upper estimate", f"₹{upper:,.2f}")
                st.caption(
                    f"Nominal {coverage:.0%} conformal prediction interval. "
                    "This is a statistical range, not a guaranteed price."
                )
            else:
                st.warning("Prediction interval is not available. Run Notebook 06.")

            with st.expander("View entered flight details"):
                st.dataframe(flight_input, use_container_width=True)

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# -------------------------------------------------
# EXPLAIN MY FARE
# -------------------------------------------------

elif page == "Explain My Fare":
    st.header("Explain My Fare")
    st.write(
        "Understand the model's overall feature importance and see how your "
        "selected flight details affect its prediction."
    )

    # Global feature importance from Notebook 05
    st.subheader("1. What matters to the model overall?")

    importance_path = OUTPUT_FOLDER / "feature_importance.csv"

    if importance_path.exists():
        importance = pd.read_csv(importance_path)

        if not importance.empty and {"Feature", "Importance"}.issubset(importance.columns):
            importance = importance.sort_values("Importance", ascending=False)
            top = importance.head(15).sort_values("Importance")

            st.bar_chart(top.set_index("Feature")["Importance"], horizontal=True)
            st.dataframe(importance.head(15), use_container_width=True)
            st.caption(
                "This is permutation feature importance. It shows how much model "
                "performance changes when a feature is shuffled across the dataset. "
                "It describes overall model behaviour, not an individual prediction."
            )
        else:
            st.info("The feature importance file is empty or does not have the expected columns.")
    else:
        st.info("Run Notebook 05 to generate feature_importance.csv.")

    st.divider()
    st.subheader("2. Why did the model predict this fare?")
    st.write(
        "Enter a flight profile. SmartFare compares its prediction with a reference "
        "flight profile made from typical values in the dataset."
    )

    explanation_input = create_flight_input()

    if explanation_input is not None and st.button("Explain This Fare", type="primary"):
        try:
            selected_fare = float(model.predict(explanation_input)[0])

            # Create a typical reference flight using median/mode values.
            reference_values = {}

            for feature in metadata["features"]:
                if feature in metadata["categorical_features"]:
                    common_values = data[feature].dropna()
                    if not common_values.empty:
                        reference_values[feature] = common_values.mode().iloc[0]
                    else:
                        reference_values[feature] = explanation_input.iloc[0][feature]
                else:
                    numeric_values = pd.to_numeric(data[feature], errors="coerce").dropna()
                    if not numeric_values.empty:
                        reference_values[feature] = float(numeric_values.median())
                    else:
                        reference_values[feature] = explanation_input.iloc[0][feature]

            reference_input = pd.DataFrame(
                [reference_values],
                columns=metadata["features"]
            )
            reference_fare = float(model.predict(reference_input)[0])

            fare_col, reference_col = st.columns(2)
            fare_col.metric("Your predicted fare", f"₹{selected_fare:,.2f}")
            reference_col.metric("Typical reference fare", f"₹{reference_fare:,.2f}")

            st.subheader("Feature-by-feature comparison")

            local_results = []

            # Change one input feature at a time to its typical dataset value.
            for feature in metadata["features"]:
                changed_input = explanation_input.copy()
                changed_input.loc[0, feature] = reference_values[feature]

                alternative_fare = float(model.predict(changed_input)[0])
                impact = selected_fare - alternative_fare

                local_results.append({
                    "Feature": feature.replace("_", " "),
                    "Your selected value": str(explanation_input.iloc[0][feature]),
                    "Typical dataset value": str(reference_values[feature]),
                    "Fare difference (₹)": round(impact, 2),
                    "Interpretation": (
                        "Raises prediction vs typical value" if impact > 0
                        else "Lowers prediction vs typical value" if impact < 0
                        else "No change in this comparison"
                    )
                })

            local_results = pd.DataFrame(local_results)
            local_results["Absolute difference"] = local_results["Fare difference (₹)"].abs()
            local_results = local_results.sort_values(
                "Absolute difference", ascending=False
            )

            st.dataframe(
                local_results.drop(columns=["Absolute difference"]),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "How to read this: SmartFare changes one feature to its typical "
                "dataset value while keeping the other selected values unchanged. "
                "The fare difference is a model-based comparison, not a causal effect. "
                "These individual differences may not add up to the total fare difference."
            )

            with st.expander("View your flight details and reference profile"):
                st.write("Your selected flight")
                st.dataframe(explanation_input, use_container_width=True)
                st.write("Typical reference flight")
                st.dataframe(reference_input, use_container_width=True)

            # SHAP explains how each feature contributes to this prediction.
            st.subheader("3. SHAP explanation for this flight")
            st.write(
                "The waterfall chart starts from the model's average prediction "
                "for a small background sample and shows how each selected feature "
                "moves the prediction up or down."
            )

            try:
                import shap
                import matplotlib.pyplot as plt

                feature_names = metadata["features"]

                # Use a small representative background sample to keep SHAP practical.
                background = data[feature_names].dropna()
                if background.empty:
                    st.warning("SHAP background data is not available.")
                else:
                    background = background.sample(
                        n=min(20, len(background)),
                        random_state=42
                    )

                    def predict_fare_for_shap(values):
                        input_frame = pd.DataFrame(values, columns=feature_names)
                        return np.asarray(model.predict(input_frame)).reshape(-1)

                    shap_explainer = shap.KernelExplainer(
                        predict_fare_for_shap,
                        background
                    )

                    shap_values = shap_explainer.shap_values(
                        explanation_input[feature_names],
                        nsamples=min(150, 2 * len(feature_names) + 50)
                    )

                    # Support both older and newer SHAP output formats.
                    if isinstance(shap_values, list):
                        shap_values = shap_values[0]

                    shap_values = np.asarray(shap_values)
                    if shap_values.ndim == 2:
                        shap_values = shap_values[0]
                    elif shap_values.ndim == 3:
                        shap_values = shap_values[0, :, 0]

                    base_value = np.asarray(shap_explainer.expected_value).reshape(-1)[0]

                    shap_explanation = shap.Explanation(
                        values=shap_values,
                        base_values=float(base_value),
                        data=explanation_input.iloc[0][feature_names].to_numpy(),
                        feature_names=feature_names
                    )

                    figure = plt.figure()
                    shap.plots.waterfall(shap_explanation, max_display=15, show=False)
                    st.pyplot(figure, clear_figure=True)
                    plt.close(figure)

                    st.caption(
                        "Positive SHAP values push the predicted fare higher; "
                        "negative SHAP values push it lower. SHAP values explain "
                        "the model prediction, not real-world causation."
                    )

                    shap_summary = pd.DataFrame({
                        "Feature": feature_names,
                        "SHAP value": shap_values
                    })
                    shap_summary["Absolute SHAP value"] = shap_summary["SHAP value"].abs()
                    shap_summary = shap_summary.sort_values(
                        "Absolute SHAP value", ascending=False
                    )

                    st.write("Feature contribution values")
                    st.dataframe(
                        shap_summary.drop(columns=["Absolute SHAP value"]),
                        use_container_width=True,
                        hide_index=True
                    )

            except ImportError:
                st.warning(
                    "SHAP is not installed in this Python environment. "
                    "Open the VS Code terminal and run: pip install shap"
                )
            except Exception as shap_error:
                st.warning(f"SHAP explanation could not be generated: {shap_error}")
                st.caption(
                    "The fare prediction and feature comparison above are still available."
                )

        except Exception as error:
            st.error(f"Could not generate fare explanation: {error}")

    st.divider()
    st.subheader("Features used by SmartFare")
    st.write(", ".join(metadata["features"]))


# -------------------------------------------------
# BOOKING INSIGHTS
# -------------------------------------------------

elif page == "Booking Insights":
    st.header("Booking Window Insights")

    booking_path = OUTPUT_FOLDER / "fare_by_booking_window.csv"

    if booking_path.exists():
        booking = pd.read_csv(booking_path)
        st.subheader("Average fare by booking window")

        if "Booking_window" in booking.columns and "mean" in booking.columns:
            st.bar_chart(booking.set_index("Booking_window")["mean"])

        st.dataframe(booking, use_container_width=True)
    else:
        st.info("Run Notebook 03 to generate booking-window fare analysis.")

    performance_path = OUTPUT_FOLDER / "booking_window_test_performance.csv"

    if performance_path.exists():
        performance = pd.read_csv(performance_path)
        st.subheader("Test error across booking windows")
        st.dataframe(performance, use_container_width=True)

        if "Booking_window" in performance.columns and "MAE" in performance.columns:
            st.bar_chart(performance.set_index("Booking_window")["MAE"])


# -------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------

elif page == "Model Performance":
    st.header("Model Performance")

    metrics_path = OUTPUT_FOLDER / "final_test_metrics.csv"
    comparison_path = OUTPUT_FOLDER / "model_comparison.csv"

    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)

        if not metrics.empty:
            result = metrics.iloc[0]
            a, b, c = st.columns(3)
            a.metric("MAE", f"{result['MAE']:,.2f}")
            b.metric("RMSE", f"{result['RMSE']:,.2f}")
            c.metric("R² Score", f"{result['R2']:.4f}")
    else:
        st.info("Run Notebook 05 to generate final test metrics.")

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        st.subheader("Validation model comparison")
        st.dataframe(comparison, use_container_width=True)

        if "Model" in comparison.columns and "MAE" in comparison.columns:
            st.bar_chart(comparison.set_index("Model")["MAE"])

    conformal_path = OUTPUT_FOLDER / "conformal_test_summary.csv"

    if conformal_path.exists():
        st.subheader("Conformal prediction results")
        st.dataframe(pd.read_csv(conformal_path), use_container_width=True)


st.divider()
st.caption(
    "SmartFare | Estimates are based on the supplied historical dataset, "
    "not real-time airline inventory or live fares."
)
