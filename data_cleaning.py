import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("train.csv")
print("Original shape:", df.shape)

# 2. Check missing values and duplicates
print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate IDs:", df["id"].duplicated().sum())

# 3. Convert date columns
for col in ["pickup_datetime", "dropoff_datetime"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# 4. Remove duplicates
df = df.drop_duplicates()
df = df.drop_duplicates(subset=["id"], keep="first")

# 5. Handle missing values in required columns
required_cols = [
    "id", "vendor_id", "pickup_datetime", "dropoff_datetime",
    "passenger_count", "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag",
    "trip_duration"
]
df = df.dropna(subset=required_cols)

# 6. Remove unreasonable categorical and numeric values
df = df[df["vendor_id"].isin([1, 2])]
df = df[df["store_and_fwd_flag"].isin(["N", "Y"])]
df = df[df["passenger_count"].between(1, 6)]
df = df[df["trip_duration"].between(1, 86400)]  # maximum 24 hours

# 7. Validate NYC-area coordinates (broad geographic limits)
df = df[
    df["pickup_longitude"].between(-75.0, -72.5) &
    df["dropoff_longitude"].between(-75.0, -72.5) &
    df["pickup_latitude"].between(39.5, 42.5) &
    df["dropoff_latitude"].between(39.5, 42.5)
]

# 8. Remove trips with drop-off before pick-up
df = df[df["dropoff_datetime"] >= df["pickup_datetime"]]

# 9. Detect outliers using IQR (trip_duration)
Q1 = df["trip_duration"].quantile(0.25)
Q3 = df["trip_duration"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = max(1, Q1 - 1.5 * IQR)
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["trip_duration"] < lower_bound) |
    (df["trip_duration"] > upper_bound)
]
print("IQR lower bound:", lower_bound)
print("IQR upper bound:", upper_bound)
print("IQR outliers detected:", len(outliers))

# We do not delete every IQR outlier because a long taxi trip can be valid.
# Extreme durations above 24 hours were already removed in step 6.

# 10. Compare before and after
print("\nCleaned shape:", df.shape)
print("Missing values after cleaning:", df.isnull().sum().sum())
print("Duplicate rows after cleaning:", df.duplicated().sum())
print("Duplicate IDs after cleaning:", df["id"].duplicated().sum())

# 11. Save cleaned dataset
df.to_csv("cleaned_train.csv", index=False)
print("Saved as cleaned_train.csv")
