import pandas as pd

# Load dataset
file_path = "HHS_Unaccompanied_Alien_Children_Program.csv"
df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

# Remove completely empty rows and columns
df.dropna(how="all", inplace=True)
df.dropna(axis=1, how="all", inplace=True)

# Clean column names
df.columns = df.columns.str.strip()

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Remove rows where Date is missing or invalid
df = df.dropna(subset=["Date"])

# Clean numeric columns
numeric_columns = [col for col in df.columns if col != "Date"]

for column in numeric_columns:
    df[column] = (
        df[column]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df[column] = pd.to_numeric(df[column], errors="coerce")

# Sort data by date
df = df.sort_values("Date").reset_index(drop=True)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display basic information
print("\nCleaned Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nDataset Statistics:")
print(df.describe())

# Save cleaned dataset
df.to_csv("cleaned_uac_data.csv", index=False)

print("\nData cleaning completed successfully!")
print("Cleaned dataset saved as: cleaned_uac_data.csv")
import matplotlib.pyplot as plt

# Main columns
hhs_care = "Children in HHS Care"
discharged = "Children discharged from HHS Care"
transferred = "Children transferred out of CBP custody"

# Create Net Pressure indicator
df["Net Pressure"] = df[transferred] - df[discharged]

# 7-day and 14-day rolling averages
df["HHS Care 7-Day Average"] = df[hhs_care].rolling(7).mean()
df["HHS Care 14-Day Average"] = df[hhs_care].rolling(14).mean()

# Plot HHS Care Load
plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df[hhs_care], label="Daily HHS Care")
plt.plot(df["Date"], df["HHS Care 7-Day Average"], label="7-Day Average")

plt.title("Children in HHS Care Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Children")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("hhs_care_trend.png")
plt.show()

# Plot Transfers vs Discharges
plt.figure(figsize=(12, 6))
plt.plot(df["Date"], df[transferred], label="Transfers")
plt.plot(df["Date"], df[discharged], label="Discharges")

plt.title("Transfers vs Discharges Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Children")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("transfers_vs_discharges.png")
plt.show()

# Save dataset with engineered features
df.to_csv("processed_uac_data.csv", index=False)

print("\nEDA and Feature Engineering completed successfully!")
print("processed_uac_data.csv created successfully!")