# California-House-Price-Prediction-Machine-learning
Developed a California House Price Prediction web application using Python, Scikit-learn, and Random Forest Regression. Implemented data preprocessing, feature engineering, and categorical encoding, with a Flask-based interactive interface to predict house prices based on user inputs.

# 🏡 California House Price Prediction App

A Flask web application that estimates the median house value of a California district using a **Random Forest** regression model trained on the classic California Housing dataset (~20,640 records).

Enter location, housing, and demographic details into the web form and get an instant price estimate.

> ⚠️ **Disclaimer:** This project is for educational purposes only. Predictions are statistical estimates, not official property appraisals.

---

## ✨ Features

- Clean, responsive web UI built with HTML and CSS
- Random Forest regressor with a full scikit-learn preprocessing pipeline
- Engineered features: rooms per household, bedrooms per room, population per household
- Handles missing values (median / most-frequent imputation) and categorical data (one-hot encoding)
- Income-stratified train/test split for a representative evaluation
- Server-side input validation with friendly error messages

---

## 🧰 Tech Stack

| Layer            | Tools                                |
| ---------------- | ------------------------------------ |
| Language         | Python 3.10+                         |
| Web framework    | Flask                                |
| ML               | scikit-learn (RandomForestRegressor) |
| Data handling    | pandas, NumPy                        |
| Model persistence| joblib                               |
| Frontend         | HTML, CSS (Jinja2 templates)         |

---

## 📁 Project Structure

```
california_house_prediction_app/
├── app.py              # Flask app and /predict endpoint
├── train_model.py      # Trains the model and saves model.pkl / pipeline.pkl
├── housing.csv         # California housing dataset
├── model.pkl           # Trained Random Forest model
├── pipeline.pkl        # Fitted preprocessing pipeline
├── requirements.txt    # Python dependencies
├── templates/
│   └── index.html      # Web form and result display
└── static/
    └── style.css       # Styling
```

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model *(optional if `model.pkl` and `pipeline.pkl` are already present)*

```bash
python train_model.py
```

This prints the cross-validation RMSE and held-out test RMSE, then saves `model.pkl` and `pipeline.pkl`. Training may take a few minutes.

### 3. Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🧪 How to Use

Fill in the form and click **Estimate home value**:

| Field                | Description                                          | Example   |
| -------------------- | ---------------------------------------------------- | --------- |
| Longitude            | Geographic longitude                                 | `-122.23` |
| Latitude             | Geographic latitude                                  | `37.88`   |
| Median age of homes  | Median age of houses in the block                    | `25`      |
| Median income        | Median income in tens of thousands of dollars        | `4.5`     |
| Total rooms          | Total rooms in the block                             | `2500`    |
| Total bedrooms       | Total bedrooms in the block                          | `500`     |
| Population           | Block population                                     | `1200`    |
| Households           | Number of households                                 | `450`     |
| Ocean proximity      | `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN` | `NEAR BAY` |

The estimated value is displayed below the form.

---

## 🧠 Model Details

**Target:** `median_house_value`

**Input features**

- Numeric: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`
- Engineered: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`
- Categorical: `ocean_proximity`

**Preprocessing pipeline**

- Numeric: median imputation → standard scaling
- Categorical: most-frequent imputation → one-hot encoding (unknown categories ignored)

**Model:** `RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=3, random_state=42)`

**Evaluation:** 80/20 split stratified by income category, plus 5-fold cross-validation on the training set (metric: RMSE). Run `train_model.py` to see the scores on your machine.

---

## 🔒 Input Validation

The `/predict` endpoint rejects:

- Non-numeric values
- `households` or `total_rooms` ≤ 0
- Negative `total_bedrooms`, `population`, or `median_income`

---

## 🛠️ Possible Improvements

- Try other models (Gradient Boosting, XGBoost) and hyperparameter tuning with `GridSearchCV`
- Add an interactive map for picking latitude/longitude
- Expose a JSON API endpoint
- Containerize with Docker and deploy (Render, Railway, Heroku, etc.)
- Use `gunicorn` instead of the Flask dev server for production

---

## 📊 Dataset

The dataset is based on the 1990 California census (the well-known *California Housing Prices* dataset, originally from the StatLib repository and popularized by *Hands-On Machine Learning* by Aurélien Géron). Each row represents a census block group.

---

## 📄 License

Add a license of your choice (e.g., [MIT](https://choosealicense.com/licenses/mit/)) before publishing.

---

## 🙋 Author

**Your Name** — [GitHub](https://github.com/<your-username>)
