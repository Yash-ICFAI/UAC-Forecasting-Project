import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="UAC Predictive Intelligence Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("processed_uac_data.csv")
    data["Date"] = pd.to_datetime(data["Date"])
    return data.sort_values("Date")


df = load_data()

hhs_col = "Children in HHS Care"
discharge_col = "Children discharged from HHS Care"
transfer_col = "Children transferred out of CBP custody"

# -----------------------------
# Header
# -----------------------------
st.title("UAC Predictive Intelligence Dashboard")
st.write(
    "Forecasting HHS care load, discharge demand and capacity pressure "
    "using historical UAC program data."
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Forecast Settings")

forecast_days = st.sidebar.slider(
    "Forecast Horizon (Days)",
    min_value=7,
    max_value=30,
    value=14
)

selected_model = st.sidebar.selectbox(
    "Select Forecasting Model",
    [
        "Naive Persistence",
        "7-Day Moving Average",
        "Trend Forecast"
    ]
)

# -----------------------------
# Current KPIs
# -----------------------------
latest = df.iloc[-1]

current_care = latest[hhs_col]
current_discharge = latest[discharge_col]
current_transfer = latest[transfer_col]

net_pressure = current_transfer - current_discharge

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Current HHS Care Load",
    f"{current_care:,.0f}"
)

col2.metric(
    "Latest Transfers",
    f"{current_transfer:,.0f}"
)

col3.metric(
    "Latest Discharges",
    f"{current_discharge:,.0f}"
)

col4.metric(
    "Net Pressure",
    f"{net_pressure:,.0f}"
)

# -----------------------------
# Generate Future Forecast
# -----------------------------
last_date = df["Date"].max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=forecast_days,
    freq="D"
)

recent_values = df[hhs_col].dropna()

if selected_model == "Naive Persistence":

    forecast = np.repeat(
        recent_values.iloc[-1],
        forecast_days
    )

elif selected_model == "7-Day Moving Average":

    forecast = np.repeat(
        recent_values.tail(7).mean(),
        forecast_days
    )

else:

    trend_data = recent_values.tail(30).values

    x = np.arange(len(trend_data))

    coefficients = np.polyfit(
        x,
        trend_data,
        1
    )

    future_x = np.arange(
        len(trend_data),
        len(trend_data) + forecast_days
    )

    forecast = np.polyval(
        coefficients,
        future_x
    )

forecast = np.maximum(forecast, 0)

# Confidence Interval
historical_error = recent_values.diff().dropna().std()

lower_bound = np.maximum(
    forecast - (1.96 * historical_error),
    0
)

upper_bound = (
    forecast + (1.96 * historical_error)
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecast": forecast,
    "Lower Bound": lower_bound,
    "Upper Bound": upper_bound
})

# -----------------------------
# Future Care Load Forecast
# -----------------------------
st.header("Future Care Load Forecast")

fig, ax = plt.subplots(figsize=(12, 5))

historical = df.tail(90)

ax.plot(
    historical["Date"],
    historical[hhs_col],
    label="Historical Care Load"
)

ax.plot(
    forecast_df["Date"],
    forecast_df["Forecast"],
    label="Forecast"
)

ax.fill_between(
    forecast_df["Date"],
    forecast_df["Lower Bound"],
    forecast_df["Upper Bound"],
    alpha=0.2,
    label="95% Confidence Interval"
)

ax.set_xlabel("Date")
ax.set_ylabel("Children in HHS Care")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# -----------------------------
# Discharge Demand Forecast
# -----------------------------
st.header("Discharge Demand Forecast")

average_discharge = (
    df[discharge_col]
    .tail(14)
    .mean()
)

discharge_forecast = np.repeat(
    average_discharge,
    forecast_days
)

discharge_df = pd.DataFrame({
    "Date": future_dates,
    "Expected Discharges": discharge_forecast
})

st.line_chart(
    discharge_df.set_index("Date")
)

# -----------------------------
# Capacity Stress Indicator
# -----------------------------
st.header("Capacity Stress Early Warning")

recent_transfer_average = (
    df[transfer_col]
    .tail(14)
    .mean()
)

recent_discharge_average = (
    df[discharge_col]
    .tail(14)
    .mean()
)

pressure = (
    recent_transfer_average
    - recent_discharge_average
)

if pressure > 20:

    st.error(
        "HIGH RISK: Incoming transfers are significantly "
        "higher than discharge capacity."
    )

elif pressure > 0:

    st.warning(
        "MODERATE RISK: Transfers are slightly higher "
        "than expected discharges."
    )

else:

    st.success(
        "LOW RISK: Current discharge capacity appears "
        "sufficient for incoming transfers."
    )

# -----------------------------
# Model Comparison
# -----------------------------
st.header("Model Performance Comparison")

try:

    model_results = pd.read_csv(
        "model_results.csv"
    )

    st.dataframe(
        model_results,
        use_container_width=True
    )

    best_model = model_results.loc[
        model_results["MAE"].idxmin(),
        "Model"
    ]

    st.success(
        f"Best performing model based on MAE: {best_model}"
    )

except FileNotFoundError:

    st.info(
        "Run model_training.py to generate model comparison results."
    )

# -----------------------------
# Scenario Comparison
# -----------------------------
st.header("Scenario Comparison")

scenario = st.selectbox(
    "Select Intake Scenario",
    [
        "Normal",
        "10% Increase",
        "25% Increase"
    ]
)

if scenario == "Normal":

    multiplier = 1.0

elif scenario == "10% Increase":

    multiplier = 1.10

else:

    multiplier = 1.25


scenario_forecast = forecast * multiplier

scenario_df = pd.DataFrame({
    "Date": future_dates,
    "Base Forecast": forecast,
    "Scenario Forecast": scenario_forecast
})

st.line_chart(
    scenario_df.set_index("Date")
)

# -----------------------------
# Forecast Data
# -----------------------------
st.header("Forecast Data")

st.dataframe(
    forecast_df,
    use_container_width=True
)

st.download_button(
    "Download Forecast CSV",
    data=forecast_df.to_csv(index=False),
    file_name="uac_future_forecast.csv",
    mime="text/csv"
)

st.caption(
    "UAC Predictive Intelligence Project | "
    "Time-Series Forecasting and Capacity Planning"
)