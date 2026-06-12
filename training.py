# =========================================
# YOUTUBE TREND PREDICTION TRAINING SYSTEM
# =========================================

# =========================================
# IMPORT LIBRARIES
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =========================================
# LOAD DATASET
# =========================================
dataset_path = "dataset.csv"

df = pd.read_csv(dataset_path)

print("\nDATASET LOADED SUCCESSFULLY")
print(df.shape)

# =========================================
# DISPLAY COLUMNS
# =========================================
print("\nDATASET COLUMNS")
print(df.columns.tolist())

# =========================================
# SELECT TOP 10 IMPORTANT FEATURES
# =========================================
selected_features = [
    'views',
    'likes',
    'dislikes',
    'comment_count',
    'engagement_rate',
    'like_ratio',
    'comment_ratio',
    'title_length',
    'publish_hour',
    'category_id'
]

# =========================================
# KEEP ONLY REQUIRED COLUMNS
# =========================================
df = df[selected_features + ['is_trending']]

# =========================================
# HANDLE MISSING VALUES
# =========================================
df.fillna(0, inplace=True)

# =========================================
# SPLIT FEATURES AND TARGET
# =========================================
X = df.drop('is_trending', axis=1)

y = df['is_trending']

# =========================================
# FEATURE SCALING
# =========================================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# SAVE SCALER
# =========================================
joblib.dump(scaler, "scaler.pkl")

print("\nSCALER SAVED SUCCESSFULLY")

# =========================================
# TRAIN TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA SHAPE :", X_train.shape)
print("TESTING DATA SHAPE  :", X_test.shape)

# =========================================
# CREATE MODELS
# =========================================
models = {

    "Logistic Regression": LogisticRegression(),

    "Random Forest": RandomForestClassifier(),

    "Support Vector Machine": SVC(probability=True)
}

# =========================================
# STORE RESULTS
# =========================================
results = []

# =========================================
# TRAIN MODELS
# =========================================
for model_name, model in models.items():

    print("\n" + "="*60)
    print(f"TRAINING : {model_name}")
    print("="*60)

    # =====================================
    # TRAIN MODEL
    # =====================================
    model.fit(X_train, y_train)

    # =====================================
    # PREDICTION
    # =====================================
    y_pred = model.predict(X_test)

    # =====================================
    # METRICS
    # =====================================
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    # =====================================
    # STORE RESULTS
    # =====================================
    results.append([
        model_name,
        accuracy,
        precision,
        recall,
        f1
    ])

    # =====================================
    # PRINT METRICS
    # =====================================
    print(f"\nAccuracy  : {accuracy:.4f}")

    print(f"Precision : {precision:.4f}")

    print(f"Recall    : {recall:.4f}")

    print(f"F1 Score  : {f1:.4f}")

    # =====================================
    # CLASSIFICATION REPORT
    # =====================================
    print("\nCLASSIFICATION REPORT")

    print(classification_report(y_test, y_pred))

    # =====================================
    # CONFUSION MATRIX
    # =====================================
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f'Confusion Matrix - {model_name}')

    plt.xlabel('Predicted')

    plt.ylabel('Actual')

    plt.show()

    # =====================================
    # SAVE MODEL
    # =====================================
    model_filename = model_name.replace(" ", "_") + ".pkl"

    joblib.dump(model, model_filename)

    print(f"\nMODEL SAVED : {model_filename}")

# =========================================
# RESULTS DATAFRAME
# =========================================
results_df = pd.DataFrame(
    results,
    columns=[
        'Model',
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score'
    ]
)

# =========================================
# DISPLAY RESULTS
# =========================================
print("\nFINAL MODEL RESULTS")
print(results_df)

# =========================================
# SAVE RESULTS
# =========================================
results_df.to_csv(
    "model_results.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")

# =========================================
# MODEL COMPARISON GRAPH
# =========================================
plt.figure(figsize=(10,6))

x = np.arange(len(results_df['Model']))

width = 0.2

plt.bar(
    x - width,
    results_df['Accuracy'],
    width,
    label='Accuracy'
)

plt.bar(
    x,
    results_df['Precision'],
    width,
    label='Precision'
)

plt.bar(
    x + width,
    results_df['Recall'],
    width,
    label='Recall'
)

plt.xticks(
    x,
    results_df['Model']
)

plt.ylabel("Score")

plt.title("MODEL PERFORMANCE COMPARISON")

plt.legend()

plt.show()

# =========================================
# F1 SCORE GRAPH
# =========================================
plt.figure(figsize=(8,5))

sns.barplot(
    x='Model',
    y='F1 Score',
    data=results_df
)

plt.title("F1 SCORE COMPARISON")

plt.ylabel("F1 Score")

plt.show()

# =========================================
# FEATURE IMPORTANCE
# =========================================
rf_model = models['Random Forest']

feature_importance = pd.DataFrame({

    'Feature': X.columns,

    'Importance': rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

# =========================================
# DISPLAY FEATURE IMPORTANCE
# =========================================
print("\nFEATURE IMPORTANCE")
print(feature_importance)

# =========================================
# FEATURE IMPORTANCE GRAPH
# =========================================
plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("FEATURE IMPORTANCE - RANDOM FOREST")

plt.show()

# =========================================
# BEST MODEL
# =========================================
best_model = results_df.sort_values(
    by='Accuracy',
    ascending=False
).iloc[0]

print("\nBEST MODEL")
print(best_model)

# =========================================
# FINISHED
# =========================================
print("\nPROJECT TRAINING COMPLETED SUCCESSFULLY")
