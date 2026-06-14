"""
train_model.py
================
PART 1: DATA PREPARATION & MODEL TRAINING

What this script does:
  1. Loads your raw CSV dataset
  2. Auto-detects / normalizes columns to: price, view, size, location
     (works with the simple schema price/view/size/location, AND with
      richer real-world exports that have different column names)
  3. Cleans missing values
  4. One-hot encodes the 'location' column
  5. Splits data into train/test sets (80/20)
  6. Trains 3 models: Linear Regression, Random Forest, Gradient Boosting
  7. Compares performance with R^2, MAE, RMSE
  8. Saves the BEST model + the preprocessor (encoder + feature list) as .pkl

USAGE:
    python train_model.py my_data.csv
    (if no filename given, defaults to "sample_real_estate.csv")

OUTPUT FILES (created in this folder):
    model.pkl        -> best trained model
    preprocessor.pkl -> encoder + column info needed by the API
    locations.json   -> list of valid location values (used by Streamlit app)
"""

import sys
import json
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ----------------------------------------------------------------------
# STEP 1: Load the raw dataset
# ----------------------------------------------------------------------
INPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else "sample_real_estate.csv"
print(f"Loading dataset: {INPUT_FILE}")
raw = pd.read_csv(INPUT_FILE)
print(f"  -> {raw.shape[0]} rows, {raw.shape[1]} columns")
print(f"  -> columns found: {list(raw.columns)}")


# ----------------------------------------------------------------------
# STEP 2: Normalize columns to the standard schema:
#         price (float), view (0/1), size (float), location (string)
#
# This block tries to be flexible so the script works whether your CSV
# already has price/view/size/location, OR has different real-world
# column names (e.g. price_in_USD, apartment_total_area, country).
# ----------------------------------------------------------------------
df = pd.DataFrame()

cols_lower = {c.lower(): c for c in raw.columns}


def find_col(*candidates):
    """Return the first matching column name (case-insensitive), or None."""
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    return None


def parse_area(value):
    """Turn strings like '120 m²' or '850 sqft' into a plain float."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[\d.]+", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


# --- price ---
price_col = find_col("price", "price_in_usd", "price_usd", "cost")
if price_col is None:
    raise ValueError("Could not find a price column in the dataset.")
df["price"] = pd.to_numeric(raw[price_col], errors="coerce")

# --- size ---
size_col = find_col("size", "apartment_total_area", "total_area", "area",
                     "sqft", "square_feet", "living_area")
if size_col is None:
    raise ValueError("Could not find a size/area column in the dataset.")
df["size"] = raw[size_col].apply(parse_area)

# --- view ---
view_col = find_col("view", "has_view")
if view_col is not None:
    # Accept 0/1, True/False, "yes"/"no"
    df["view"] = (
        raw[view_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"1": 1, "0": 0, "true": 1, "false": 0,
              "yes": 1, "no": 0, "y": 1, "n": 0})
    )
    df["view"] = df["view"].fillna(0).astype(int)
else:
    # No view info available in this dataset -> default to 0 for all rows.
    print("  -> No 'view' column found. Defaulting view=0 for all rows.")
    df["view"] = 0

# --- location ---
location_col = find_col("location", "city", "country", "region")
if location_col is None:
    raise ValueError("Could not find a location column in the dataset.")

df["location"] = raw[location_col].astype(str).str.strip()

# If location has too many unique values (e.g. free-text addresses),
# fall back to 'country' (or another lower-cardinality column) so that
# one-hot encoding stays manageable.
MAX_CATEGORIES = 50
if df["location"].nunique() > MAX_CATEGORIES:
    fallback_col = find_col("country", "city", "region")
    if fallback_col is not None and fallback_col != location_col:
        print(f"  -> 'location' has {df['location'].nunique()} unique values "
              f"(> {MAX_CATEGORIES}). Using '{fallback_col}' instead.")
        df["location"] = raw[fallback_col].astype(str).str.strip()
    else:
        # Keep only the top N most frequent locations, group the rest as "Other"
        top = df["location"].value_counts().nlargest(MAX_CATEGORIES).index
        df["location"] = df["location"].where(df["location"].isin(top), "Other")
        print(f"  -> Grouped rare locations into 'Other' "
              f"(kept top {MAX_CATEGORIES}).")


# ----------------------------------------------------------------------
# STEP 3: Clean missing / invalid values
# ----------------------------------------------------------------------
before = len(df)
df = df.dropna(subset=["price", "size", "location"])
df = df[(df["price"] > 0) & (df["size"] > 0)]
after = len(df)
print(f"  -> Dropped {before - after} rows with missing/invalid price, size, "
      f"or location ({after} rows remain).")

if after < 10:
    raise ValueError("Not enough valid rows remain after cleaning. "
                      "Check your column names/values.")


# ----------------------------------------------------------------------
# STEP 4: One-hot encode the 'location' column
# ----------------------------------------------------------------------
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
location_encoded = encoder.fit_transform(df[["location"]])
location_feature_names = encoder.get_feature_names_out(["location"]).tolist()

location_df = pd.DataFrame(location_encoded, columns=location_feature_names,
                            index=df.index)

# Final feature matrix: view, size, + one-hot location columns
X = pd.concat([df[["view", "size"]], location_df], axis=1)
y = df["price"]

feature_columns = X.columns.tolist()
print(f"  -> Final feature set ({len(feature_columns)} columns): "
      f"{feature_columns[:6]}{' ...' if len(feature_columns) > 6 else ''}")


# ----------------------------------------------------------------------
# STEP 5: Train / test split (80/20)
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  -> Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")


# ----------------------------------------------------------------------
# STEP 6: Train 3 models
# ----------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

results = {}
print("\nTraining models...")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    results[name] = {"model": model, "r2": r2, "mae": mae, "rmse": rmse}
    print(f"  {name:20s} | R^2: {r2:7.4f} | MAE: {mae:12,.2f} | RMSE: {rmse:12,.2f}")


# ----------------------------------------------------------------------
# STEP 7: Pick the best model (highest R^2)
# ----------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["r2"])
best_model = results[best_name]["model"]
print(f"\nBest model: {best_name} "
      f"(R^2 = {results[best_name]['r2']:.4f}, MAE = {results[best_name]['mae']:,.2f})")


# ----------------------------------------------------------------------
# STEP 8: Save the best model + preprocessor
# ----------------------------------------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

preprocessor = {
    "encoder": encoder,
    "feature_columns": feature_columns,
    "numeric_columns": ["view", "size"],
    "best_model_name": best_name,
}
with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

# Save the list of valid locations (for the Streamlit dropdown)
locations_list = sorted(df["location"].unique().tolist())
with open("locations.json", "w") as f:
    json.dump(locations_list, f, indent=2)

print("\nSaved files:")
print("  - model.pkl        (best trained model)")
print("  - preprocessor.pkl (encoder + feature info)")
print("  - locations.json   (valid location values)")
print("\nDone! You can now run the API (api.py).")
