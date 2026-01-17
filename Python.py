# ================================
# IoT Sensor Data Analysis Script
# ================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------
# 1. Load dataset
# -----------------
df = pd.read_csv("sensor_dataset_sample.csv")

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# -----------------
# 2. Preprocessing
# -----------------
# Ensure numeric types
for col in ["temperature_C", "humidity_%", "soil_moisture_%", "conductivity_uScm"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Handle missing values (leave as NaN for analysis)
print("Missing values per column:")
print(df.isna().sum())

# -----------------
# 3. Summary Stats
# -----------------
print("\nDescriptive statistics:")
print(df.describe())

# Grouped by sensor
print("\nGrouped by sensor:")
print(df.groupby("sensor_id")[["temperature_C","soil_moisture_%","conductivity_uScm"]].mean())

# -----------------
# 4. Time Series Plots
# -----------------
plt.figure(figsize=(12,5))
sns.lineplot(data=df[df["sensor_type"]=="EM300-TH"], x="timestamp", y="temperature_C", label="Air Temp (EM300-TH)")
sns.lineplot(data=df[df["sensor_type"]=="EM500-SMTC"], x="timestamp", y="temperature_C", label="Soil Temp (EM500-SMTC)")
plt.title("Temperature Time Series")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(12,5))
sns.lineplot(data=df[df["sensor_type"]=="EM300-TH"], x="timestamp", y="humidity_%", label="Humidity")
plt.title("Humidity Time Series (Air Sensor)")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(12,5))
sns.lineplot(data=df[df["sensor_type"]=="EM500-SMTC"], x="timestamp", y="soil_moisture_%", label="Soil Moisture")
plt.title("Soil Moisture Time Series (Soil Sensor)")
plt.xticks(rotation=45)
plt.show()

# -----------------
# 5. Correlation Heatmap
# -----------------
plt.figure(figsize=(6,5))
sns.heatmap(df[["temperature_C","humidity_%","soil_moisture_%","conductivity_uScm"]].corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Environmental Variables")
plt.show()

# -----------------
# 6. Synthetic Forecast Comparison
# -----------------
# Simulate forecast by adding small noise to temperature & humidity
forecast = df.copy()
forecast["forecast_temp"] = forecast["temperature_C"] + np.random.normal(0, 1, len(forecast))
forecast["forecast_humidity"] = forecast["humidity_%"] + np.random.normal(0, 3, len(forecast))

plt.figure(figsize=(12,5))
plt.plot(forecast["timestamp"], forecast["temperature_C"], label="Sensor Temp")
plt.plot(forecast["timestamp"], forecast["forecast_temp"], label="Forecast Temp", alpha=0.7)
plt.legend()
plt.title("Forecast vs Sensor Temperature")
plt.xticks(rotation=45)
plt.show()

# -----------------
# 7. Anomaly Detection
# -----------------
# Simple rules: spikes, nulls, or flatlines
df["temp_diff"] = df.groupby("sensor_id")["temperature_C"].diff()
anomalies = df[(df["temp_diff"].abs() > 8) | (df["temperature_C"].isna())]

print("\nDetected anomalies:")
print(anomalies[["timestamp","sensor_id","temperature_C","humidity_%","soil_moisture_%","conductivity_uScm"]].head(10))

# Save anomalies to CSV
anomalies.to_csv("sensor_anomalies.csv", index=False)
print("Anomalies saved to sensor_anomalies.csv")
