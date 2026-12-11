# ✈️ SmartFare – AI-Powered Flight Fare Prediction

SmartFare is a machine learning-based flight fare prediction system that estimates airline ticket prices using historical flight data. It combines data analysis, regression models, explainable AI, and uncertainty estimation to provide users with fare predictions along with estimated prediction intervals.

## 📌 Project Overview

Flight ticket prices fluctuate based on several factors, including airline, travel class, route, departure and arrival timings, flight duration, number of stops, and days remaining before departure.

SmartFare aims to understand these pricing patterns and build a regression-based system that predicts flight fares using historical data.

Unlike a basic prediction system, SmartFare also incorporates explainability and uncertainty estimation to make its predictions more interpretable.

## 🎯 Key Features

- **Flight Fare Prediction:** Predicts ticket prices based on user-provided flight details.
- **Exploratory Data Analysis:** Analyzes fare patterns across airlines, travel classes, routes, stops, timings, and booking windows.
- **Regression Model Comparison:** Compares baseline and machine learning regression models.
- **Model Explainability:** Uses Permutation Importance for global feature analysis and SHAP for explaining individual predictions.
- **Uncertainty Estimation:** Implements Split Conformal Prediction to generate estimated fare intervals.
- **Interactive Dashboard:** Provides a Streamlit interface for entering flight details and viewing predictions and explanations.

## 📊 Dataset

The project uses a historical flight fare dataset containing **452,088 records and 13 original columns**.

### Dataset Details

- Journey date coverage: 16 January 2023 – 6 March 2023
- Target variable: `Fare`
- Data includes airline, class, source, destination, departure time, arrival time, stops, duration, and days left before departure.

### Dataset Download

The dataset is not included in this repository because of its large file size.

**Download Dataset:** [https://www.kaggle.com/datasets/yashdharme36/airfare-ml-predicting-flight-fares/data]

After downloading, place the required files inside the `dataset/` directory.

Expected cleaned and processed files include:
- `Cleaned_dataset.csv`
- `Scraped_dataset.csv`
- `model_ready_fares.csv`

## 🧹 Data Preprocessing

The dataset preparation process includes:

- Checking dataset structure and data quality.
- Auditing missing values and duplicate records.
- Removing 6,722 exact duplicate records.
- Converting date and numerical columns into appropriate data types.
- Removing invalid fare, duration, and days-left records.
- Creating additional date-based features:
  - `Journey_month`
  - `Journey_day_of_month`
  - `Journey_weekday`

The final model-ready dataset contains **445,366 records and 16 columns**.

## 🔍 Exploratory Data Analysis

EDA was performed to understand how different flight characteristics influence ticket fares.

Key areas explored:

- Fare distribution.
- Airline-wise fare comparison.
- Economy vs Business class pricing.
- Source and destination-wise fare patterns.
- Impact of departure and arrival timings.
- Relationship between flight duration and fare.
- Effect of number of stops.
- Booking-window analysis using `Days_left`.

## 🤖 Machine Learning Models

The project compares the following regression models:

| Model | Purpose |
|---|---|
| Dummy Regressor | Baseline comparison |
| Ridge Regression | Linear regression with L2 regularization |
| Random Forest Regressor | Non-linear ensemble regression |

### Model Preprocessing

- Numerical features: Median imputation and StandardScaler.
- Categorical features: Most-frequent imputation and One-Hot Encoding.
- Scikit-learn Pipelines and ColumnTransformer are used to organize preprocessing and model training.

### Data Splitting

A chronological split based on journey dates is used:

- 70% Training
- 15% Validation
- 15% Testing

The model is selected using validation performance and evaluated on an untouched test set.

## 📈 Model Performance

The Random Forest Regressor was selected based on validation MAE.

Final test performance:

| Metric | Result |
|---|---:|
| MAE | ₹2,920.27 |
| RMSE | ₹4,712.70 |
| R² Score | 0.9381 |

The model's R² score indicates that it explains approximately 93.81% of the variation in the test-set fare values.

## 🔎 Explainable AI

SmartFare incorporates two explainability techniques:

### 1. Permutation Importance
- Measures the importance of features across the overall model.
- Identifies how much prediction error increases when a feature is shuffled.

### 2. SHAP (SHapley Additive exPlanations)
- Explains individual fare predictions.
- Uses `KernelExplainer` to estimate feature contributions.
- Uses SHAP Waterfall Plots to visualize how features push a prediction higher or lower relative to the baseline.

## 📏 Uncertainty Estimation – Split Conformal Prediction

SmartFare implements Split Conformal Prediction to generate prediction intervals around estimated fares.

The process includes:

1. Dividing data into training, calibration, and test sets.
2. Training a separate calibration-specific regression pipeline.
3. Calculating absolute prediction errors on calibration data.
4. Computing the calibration threshold (`q_hat`).
5. Generating lower and upper prediction bounds.
6. Evaluating intervals using:
   - Target Coverage
   - Observed Test Coverage
   - Average Interval Width

The implementation uses a nominal target coverage of 90% (`alpha = 0.10`).

This provides an uncertainty estimate alongside the point prediction. Actual test coverage may differ from the target, particularly when the data distribution changes over time.

## 🛠️ Technology Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Explainable AI:** SHAP
- **Visualization:** Matplotlib
- **Model Persistence:** Joblib
- **Dashboard:** Streamlit

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shraddha608/smartfare.git
cd smartfare
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the dataset using the link provided in the Dataset section and place the required files inside the `dataset/` folder.

### 5. Run the application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
SmartFare/
│
├── dataset/
│   ├── Cleaned_dataset.csv
│   ├── Scraped_dataset.csv
│   └── model_ready_fares.csv
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_conformal_prediction.ipynb
│
├── models/
│   ├── best_fare_model.joblib
│   ├── model_metadata.json
│   ├── conformal_model.joblib
│   └── conformal_parameters.json
│
├── outputs/
├── reports/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Large datasets and serialized model files are excluded from GitHub and need to be obtained or generated separately.*

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Perform systematic hyperparameter optimization.
- Explore more robust uncertainty estimation under changing fare distributions.
- Extend the dataset across a longer time period.
- Improve model performance across different routes and booking windows.

## 👩‍💻 Authors

- Shraddha Sharma
- Angelica Dhadwal

---

**SmartFare – Making flight fare predictions more understandable and informative.** ✈️
