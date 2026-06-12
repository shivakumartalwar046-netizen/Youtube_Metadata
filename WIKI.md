# YouTube Trend Prediction Project Wiki

## Project Overview

This repository contains a YouTube trending prediction system built around a Flask web app and a machine learning pipeline.

The project includes:
- A Flask web application for user login, registration, and trending prediction
- Model training and evaluation using Logistic Regression, Random Forest, and Support Vector Machine
- A console-based prediction script for local testing
- Data cleaning and feature engineering scripts
- Raw country-specific YouTube datasets and saved model artifacts

## Key Files and Purpose

### `app.py`
- Main Flask application file.
- Sets up SQLite user authentication (`app.db`).
- Loads trained models: `Logistic_Regression.pkl`, `Random_Forest.pkl`, `Support_Vector_Machine.pkl`, and feature scaler `scaler.pkl`.
- Routes provided:
  - `/` → homepage
  - `/login` → login page
  - `/register` → sign-up page
  - `/prediction` → model prediction page (requires login)
  - `/logout` → clear session
  - `/about` → about page
- In the prediction route, it computes three engineered features: `engagement_rate`, `like_ratio`, and `comment_ratio`.
- Chooses the best model by highest prediction probability confidence and returns actionable suggestions when a video is predicted not to trend.

### `training.py`
- Trains models using `dataset.csv`.
- Uses selected features:
  - `views`, `likes`, `dislikes`, `comment_count`, `engagement_rate`, `like_ratio`, `comment_ratio`, `title_length`, `publish_hour`, `category_id`
- Scales features with `StandardScaler` and saves `scaler.pkl`.
- Trains and saves:
  - `Logistic_Regression.pkl`
  - `Random_Forest.pkl`
  - `Support_Vector_Machine.pkl`
- Outputs evaluation metrics and saves them to `model_results.csv`.
- Creates and displays confusion matrices for each model.

### `testing.py`
- CLI version of the prediction system.
- Loads the same saved models and scaler.
- Prompts the user for input values.
- Prints predictions and confidences for all three models.
- Identifies the model with the highest confidence and prints final trending result.

### `data_cleaning.py`
- Intended to merge raw country-level datasets into a cleaned combined dataset.
- Reads `*videos.csv` files from a `dataset` folder.
- Creates additional features:
  - `engagement_rate`, `like_ratio`, `dislike_ratio`, `comment_ratio`, `title_length`, `tags_count`, `publish_hour`, `publish_day`
- Produces a binary label `is_trending` by marking the top 10,000 rows by views as trending and bottom 10,000 as not trending.
- Writes the balanced dataset to `balanced_youtube_trending_dataset.csv`.
- Note: the script currently uses a hard-coded absolute path: `C:\Users\Edify\Desktop\youtube\dataset`.

### Data and Artifacts
- `dataset.csv` → dataset used by `training.py`.
- `model_results.csv` → summary of model performance metrics.
- `Logistic_Regression.pkl`, `Random_Forest.pkl`, `Support_Vector_Machine.pkl` → saved trained models.
- `scaler.pkl` → feature scaler used before prediction.
- `collection_dataset/` → raw country-specific YouTube CSV files and category mapping JSON files.
- `templates/` → HTML templates for Flask views.
- `static/` → static assets and generated graphs.
- `app.db` → SQLite database for user credentials.
- `YouTube_Trend_Prediction_Report.docx` and `YouTube_Trend_Prediction_Synopsis.docx` → project documentation files.

## Web App Flow

1. User opens `/` and can navigate to login or register.
2. After authentication, the user accesses `/prediction`.
3. User enters video metrics via a form.
4. The app computes derived features and scales the input.
5. Each model makes a trending prediction with confidence scores.
6. The app selects the model with the highest confidence and presents the final result.
7. If the video is predicted not to trend, the app offers optimization suggestions.

## How to Run

1. Install required packages:
   - `flask`
   - `pandas`
   - `numpy`
   - `scikit-learn`
   - `joblib`
   - `seaborn`
   - `matplotlib`
   - `werkzeug`

2. Start the Flask app:
   - `python app.py`

3. Retrain models if needed:
   - `python training.py`

4. Run CLI test prediction:
   - `python testing.py`

## Notes and Recommendations

- `data_cleaning.py` uses an absolute dataset path. Update it to a relative repo path before running on another machine.
- `app.py` currently defines `app.secret_key` twice and uses a fixed value plus `os.urandom`; simplify to one secure source.
- Confirm that `dataset.csv` includes `is_trending` and the selected features before running `training.py`.
- The model pipeline depends on the exact feature order used during training; avoid changing feature order without retraining.
- The web app does not currently support model retraining from the UI.

## Suggested Improvements

- Add `requirements.txt` for dependency management.
- Convert `data_cleaning.py` path logic to use repo-relative paths.
- Add `README.md` or extend this `WIKI.md` with running instructions and architecture diagrams.
- Add form validation on the prediction page to prevent invalid input values.
- Secure user authentication and session handling for production use.
