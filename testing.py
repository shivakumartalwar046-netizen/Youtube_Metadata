# =========================================
# YOUTUBE TREND PREDICTION SYSTEM
# =========================================

# =========================================
# IMPORT LIBRARIES
# =========================================
import numpy as np
import joblib

# =========================================
# LOAD TRAINED MODELS
# =========================================
logistic_model = joblib.load(
    "Logistic_Regression.pkl"
)

rf_model = joblib.load(
    "Random_Forest.pkl"
)

svm_model = joblib.load(
    "Support_Vector_Machine.pkl"
)

# =========================================
# LOAD SCALER
# =========================================
scaler = joblib.load("scaler.pkl")

# =========================================
# USER INPUT
# =========================================
print("\n===== YOUTUBE TREND PREDICTION SYSTEM =====")

views = int(input("Enter Views: "))

likes = int(input("Enter Likes: "))

dislikes = int(input("Enter Dislikes: "))

comment_count = int(input("Enter Comment Count: "))

title_length = int(input("Enter Title Length: "))

publish_hour = int(input("Enter Publish Hour (0-23): "))

category_id = int(input("Enter Category ID: "))

# =========================================
# FEATURE ENGINEERING
# =========================================

engagement_rate = (
    likes + comment_count
) / (views + 1)

like_ratio = likes / (views + 1)

comment_ratio = (
    comment_count
) / (views + 1)

# =========================================
# CREATE INPUT ARRAY
# =========================================
input_data = np.array([[
    views,
    likes,
    dislikes,
    comment_count,
    engagement_rate,
    like_ratio,
    comment_ratio,
    title_length,
    publish_hour,
    category_id
]])

# =========================================
# SCALE INPUT
# =========================================
input_scaled = scaler.transform(input_data)

# =========================================
# LOGISTIC REGRESSION
# =========================================
lr_prediction = logistic_model.predict(
    input_scaled
)[0]

lr_confidence = np.max(
    logistic_model.predict_proba(input_scaled)
) * 100

# =========================================
# RANDOM FOREST
# =========================================
rf_prediction = rf_model.predict(
    input_scaled
)[0]

rf_confidence = np.max(
    rf_model.predict_proba(input_scaled)
) * 100

# =========================================
# SUPPORT VECTOR MACHINE
# =========================================
svm_prediction = svm_model.predict(
    input_scaled
)[0]

svm_confidence = np.max(
    svm_model.predict_proba(input_scaled)
) * 100

# =========================================
# DISPLAY RESULTS
# =========================================
print("\n\n========== MODEL PREDICTIONS ==========")

# =========================================
# LOGISTIC REGRESSION RESULT
# =========================================
print("\n1. Logistic Regression")
print("--------------------------------")

if lr_prediction == 1:
    print("Prediction : Trending Video")
else:
    print("Prediction : Not Trending")

print(f"Confidence : {lr_confidence:.2f}%")

# =========================================
# RANDOM FOREST RESULT
# =========================================
print("\n2. Random Forest")
print("--------------------------------")

if rf_prediction == 1:
    print("Prediction : Trending Video")
else:
    print("Prediction : Not Trending")

print(f"Confidence : {rf_confidence:.2f}%")

# =========================================
# SVM RESULT
# =========================================
print("\n3. Support Vector Machine")
print("--------------------------------")

if svm_prediction == 1:
    print("Prediction : Trending Video")
else:
    print("Prediction : Not Trending")

print(f"Confidence : {svm_confidence:.2f}%")

# =========================================
# FIND BEST MODEL
# =========================================
confidences = {

    "Logistic Regression": lr_confidence,

    "Random Forest": rf_confidence,

    "Support Vector Machine": svm_confidence
}

best_model = max(
    confidences,
    key=confidences.get
)

best_confidence = confidences[best_model]

# =========================================
# FINAL PREDICTION
# =========================================
print("\n\n========== FINAL RESULT ==========")

print(f"Best Model        : {best_model}")

print(f"Highest Confidence: {best_confidence:.2f}%")

# =========================================
# FINAL OUTPUT
# =========================================
if best_model == "Logistic Regression":
    final_prediction = lr_prediction

elif best_model == "Random Forest":
    final_prediction = rf_prediction

else:
    final_prediction = svm_prediction

# =========================================
# DISPLAY FINAL RESULT
# =========================================
if final_prediction == 1:

    print("\nFINAL OUTPUT : VIDEO IS LIKELY TO TREND")

else:

    print("\nFINAL OUTPUT : VIDEO IS NOT LIKELY TO TREND")

# =========================================
# EXTRA ANALYSIS
# =========================================
print("\n========== INPUT ANALYSIS ==========")

print(f"Views            : {views}")

print(f"Likes            : {likes}")

print(f"Dislikes         : {dislikes}")

print(f"Comments         : {comment_count}")

print(f"Engagement Rate  : {engagement_rate:.4f}")

print(f"Like Ratio       : {like_ratio:.4f}")

print(f"Comment Ratio    : {comment_ratio:.4f}")

print(f"Title Length     : {title_length}")

print(f"Publish Hour     : {publish_hour}")

print(f"Category ID      : {category_id}")

# =========================================
# FINISHED
# =========================================
print("\nPREDICTION COMPLETED SUCCESSFULLY")
