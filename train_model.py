"""
Train the California House Price Prediction model.
Run: python train_model.py
Creates model.pkl and pipeline.pkl in this project folder.
"""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "housing.csv"
MODEL_FILE = BASE_DIR / "model.pkl"
PIPELINE_FILE = BASE_DIR / "pipeline.pkl"

NUM_ATTRIBS = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
]
CAT_ATTRIBS = ["ocean_proximity"]

def add_engineered_features(df):
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"].replace(0, np.nan)
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"].replace(0, np.nan)
    df["population_per_household"] = df["population"] / df["households"].replace(0, np.nan)
    return df

def build_pipeline():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipeline, NUM_ATTRIBS),
        ("cat", cat_pipeline, CAT_ATTRIBS),
    ])

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    housing = pd.read_csv(DATA_FILE)
    required = set(NUM_ATTRIBS[:8] + CAT_ATTRIBS + ["median_house_value"])
    missing = required - set(housing.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    housing = housing.copy()
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    # Values at or below zero are rare; keep split robust if any income category is missing.
    if housing["income_cat"].isna().any():
        housing["income_cat"] = housing["income_cat"].cat.add_categories([0]).fillna(0)
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    try:
        train_index, test_index = next(split.split(housing, housing["income_cat"]))
    except ValueError:
        from sklearn.model_selection import train_test_split
        train_index, test_index = train_test_split(
            np.arange(len(housing)), test_size=0.2, random_state=42
        )

    train_set = add_engineered_features(housing.iloc[train_index].drop(columns=["income_cat"]))
    test_set = add_engineered_features(housing.iloc[test_index].drop(columns=["income_cat"]))
    y_train = train_set["median_house_value"].copy()
    X_train = train_set.drop(columns=["median_house_value"])
    y_test = test_set["median_house_value"].copy()
    X_test = test_set.drop(columns=["median_house_value"])

    pipeline = build_pipeline()
    X_train_prepared = pipeline.fit_transform(X_train)
    model = RandomForestRegressor(
        n_estimators=120, max_depth=16, min_samples_leaf=3,
        random_state=42, n_jobs=-1,
    )
    scores = cross_val_score(
        model, X_train_prepared, y_train,
        scoring="neg_root_mean_squared_error", cv=5, n_jobs=-1,
    )
    print(f"Cross-validation RMSE: {(-scores).mean():,.0f} (+/- {(-scores).std():,.0f})")
    model.fit(X_train_prepared, y_train)
    predictions = model.predict(pipeline.transform(X_test))
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    print(f"Held-out test RMSE: {rmse:,.0f}")

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print(f"Saved model: {MODEL_FILE}")
    print(f"Saved pipeline: {PIPELINE_FILE}")

if __name__ == "__main__":
    main()
