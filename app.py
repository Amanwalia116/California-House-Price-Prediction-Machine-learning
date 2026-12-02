from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
PIPELINE_PATH = BASE_DIR / "pipeline.pkl"

app = Flask(__name__)

FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
OCEAN_OPTIONS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

def load_artifacts():
    if not MODEL_PATH.exists() or not PIPELINE_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(PIPELINE_PATH)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", ocean_options=OCEAN_OPTIONS, values={}, prediction=None, error=None)

@app.route("/predict", methods=["POST"])
def predict():
    values = {key: request.form.get(key, "").strip() for key in FEATURES}
    values["ocean_proximity"] = request.form.get("ocean_proximity", "INLAND")
    try:
        numeric_values = {key: float(values[key]) for key in FEATURES}
        if numeric_values["households"] <= 0 or numeric_values["total_rooms"] <= 0:
            raise ValueError("Households and total rooms must be greater than zero.")
        if numeric_values["total_bedrooms"] < 0 or numeric_values["population"] < 0:
            raise ValueError("Bedrooms and population cannot be negative.")
        if numeric_values["median_income"] < 0:
            raise ValueError("Median income cannot be negative.")

        model, pipeline = load_artifacts()
        if model is None or pipeline is None:
            return render_template(
                "index.html", ocean_options=OCEAN_OPTIONS, values=values, prediction=None,
                error="Model files are missing. Run train_model.py first, or start the app using run_app.bat."
            )

        row = pd.DataFrame([{**numeric_values, "ocean_proximity": values["ocean_proximity"]}])
        row["rooms_per_household"] = row["total_rooms"] / row["households"]
        row["bedrooms_per_room"] = row["total_bedrooms"] / row["total_rooms"]
        row["population_per_household"] = row["population"] / row["households"]
        prepared = pipeline.transform(row)
        result = float(model.predict(prepared)[0])
        return render_template(
            "index.html", ocean_options=OCEAN_OPTIONS, values=values,
            prediction=f"${result:,.0f}", error=None
        )
    except (ValueError, TypeError) as exc:
        return render_template(
            "index.html", ocean_options=OCEAN_OPTIONS, values=values,
            prediction=None, error=f"Please check your inputs: {exc}"
        )
    except Exception as exc:
        return render_template(
            "index.html", ocean_options=OCEAN_OPTIONS, values=values,
            prediction=None, error=f"Prediction could not be generated: {exc}"
        )

if __name__ == "__main__":
    app.run(debug=True)
