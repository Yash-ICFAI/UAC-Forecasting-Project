import pandas as pd
import numpy as np
import pickle

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------
# 1. Load processed dataset
# ---------------------------------
df = pd.read_csv("processed_uac_data.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

target = "Children in HHS Care"

# ---------------------------------
# 2. Create forecasting features
# ---------------------------------
df["Lag_1"] = df[target].shift(1)
df["Lag_7"] = df[target].shift(7)
df["Lag_14"] = df[target].shift(14)

df["Rolling_Mean_7"] = df[target].shift(1).rolling(7).mean()
df["Rolling_Mean_14"] = df[target].shift(1).rolling(14).mean()

df["Rolling_Std_7"] = df[target].shift(1).rolling(7).std()
df["Rolling_Std_14"] = df[target].shift(1).rolling(14).std()

df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month

# Remove rows with missing lag values
model_data = df.dropna().copy()

features = [
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Rolling_Mean_7",
    "Rolling_Mean_14",
    "Rolling_Std_7",
    "Rolling_Std_14",
    "DayOfWeek",
    "Month"
]

X = model_data[features]
y = model_data[target]

# ---------------------------------
# 3. Time-based train-test split
# ---------------------------------
split_index = int(len(model_data) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_dates = model_data["Date"].iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ---------------------------------
# 4. Baseline Model
# ---------------------------------
baseline_predictions = X_test["Lag_1"].values

# ---------------------------------
# 5. Random Forest Model
# ---------------------------------
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# ---------------------------------
# 6. Gradient Boosting Model
# ---------------------------------
gb_model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train, y_train)

gb_predictions = gb_model.predict(X_test)

# ---------------------------------
# 7. Evaluation Function
# ---------------------------------
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # Avoid division by zero for MAPE
    actual_array = np.array(actual)
    predicted_array = np.array(predicted)

    non_zero = actual_array != 0

    mape = np.mean(
        np.abs(
            (
                actual_array[non_zero]
                - predicted_array[non_zero]
            )
            / actual_array[non_zero]
        )
    ) * 100

    print(f"\n{name}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    return mae, rmse, mape


# Evaluate all models
baseline_metrics = evaluate_model(
    "Naive Baseline Model",
    y_test,
    baseline_predictions
)

rf_metrics = evaluate_model(
    "Random Forest Model",
    y_test,
    rf_predictions
)

gb_metrics = evaluate_model(
    "Gradient Boosting Model",
    y_test,
    gb_predictions
)

# ---------------------------------
# 8. Save model comparison
# ---------------------------------
results = pd.DataFrame({
    "Model": [
        "Naive Baseline",
        "Random Forest",
        "Gradient Boosting"
    ],

    "MAE": [
        baseline_metrics[0],
        rf_metrics[0],
        gb_metrics[0]
    ],

    "RMSE": [
        baseline_metrics[1],
        rf_metrics[1],
        gb_metrics[1]
    ],

    "MAPE": [
        baseline_metrics[2],
        rf_metrics[2],
        gb_metrics[2]
    ]
})

results.to_csv(
    "model_results.csv",
    index=False
)

# ---------------------------------
# 9. Save test predictions
# ---------------------------------
predictions_df = pd.DataFrame({
    "Date": test_dates.values,
    "Actual": y_test.values,
    "Naive_Baseline": baseline_predictions,
    "Random_Forest": rf_predictions,
    "Gradient_Boosting": gb_predictions
})

predictions_df.to_csv(
    "test_predictions.csv",
    index=False
)

# ---------------------------------
# 10. Save trained models
# ---------------------------------
with open("random_forest_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

with open("gradient_boosting_model.pkl", "wb") as file:
    pickle.dump(gb_model, file)

# Save feature names
with open("model_features.pkl", "wb") as file:
    pickle.dump(features, file)

print("\nModel training completed successfully!")
print("Models and results saved successfully!")