# YouTube Trend Prediction

This repository is a YouTube trending prediction project built using Flask and machine learning models.

## Project Summary

The application predicts whether a YouTube video is likely to trend based on video metadata and engagement features.

Key components:
- `app.py`: Flask web app with user authentication and prediction interface
- `training.py`: model training script for Logistic Regression, Random Forest, and SVM
- `testing.py`: command-line prediction demonstration script
- `data_cleaning.py`: data preprocessing for raw YouTube datasets
- `dataset.csv`: dataset used for training models
- `collection_dataset/`: raw country-specific YouTube data files
- `templates/`: HTML templates for Flask views
- `static/`: static assets and generated graphs
- `app.db`: SQLite database for user credentials

## Features

- User registration and login
- Video trending prediction using three trained models
- Confidence scoring for each model
- Dynamic suggestion generation for non-trending predictions
- Dataset preprocessing and feature engineering
- Model performance comparison and saved model artifacts

## Installation

1. Clone or download the repository.
2. Install dependencies in your Python environment:

```bash
pip install flask pandas numpy scikit-learn joblib seaborn matplotlib werkzeug
```

3. Start the Flask app:

```bash
python app.py
```

4. Open the app in your browser at `http://127.0.0.1:5000/`.

## Usage

- Register a new user via `/register`.
- Login via `/login`.
- Use the `/prediction` page to enter video metrics.
- The app will predict whether the video is likely to trend.

## Scripts

### `training.py`

- Loads `dataset.csv`
- Performs feature scaling
- Trains Logistic Regression, Random Forest, and SVM models
- Saves models and scaler artifacts
- Generates `model_results.csv`

### `testing.py`

- Loads saved models and scaler
- Prompts for input values
- Outputs predictions and confidences

### `data_cleaning.py`

- Reads raw `*videos.csv` dataset files
- Creates engagement and metadata features
- Builds a balanced `is_trending` dataset

## Notes

- `data_cleaning.py` currently contains an absolute dataset path. Update it before running on a different machine.
- The app depends on saved model artifacts: `Logistic_Regression.pkl`, `Random_Forest.pkl`, `Support_Vector_Machine.pkl`, and `scaler.pkl`.
- Always retrain models if you change feature columns or data preprocessing logic.

## Recommended Improvements

- Add a `requirements.txt` and use a virtual environment.
- Fix the absolute path usage in `data_cleaning.py`.
- Improve form validation and error handling in the Flask app.
- Add a route or script to rebuild model artifacts from the UI.

## Project Documentation

- See `WIKI.md` for a more detailed repository analysis and architecture notes.
