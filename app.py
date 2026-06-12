from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import pandas as pd
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# APP CONFIG
# ==========================================================
app = Flask(__name__)
app.secret_key = "1234edvbnyg56y"

# Configures the session to remain active and persist across page navigation
app.config["SESSION_PERMANENT"] = True
app.config["SESSION_TYPE"] = "filesystem" 
# Generates a fresh key on every server boot, forcing a login if the server was restarted
app.config["SECRET_KEY"] = os.urandom(24)
app.config["SESSION_PERMANENT"] = False

ANALYSIS_FOLDER = "static/graphs"
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

# ==========================================================
# DATABASE SETUP
# ==========================================================
DB_NAME = "app.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT,
                password TEXT NOT NULL
            )
        """)

# Initialize database tables safely
init_db()

# ==========================================================
# LOAD TRAINED MODELS & SCALER
# ==========================================================
logistic_model = joblib.load("Logistic_Regression.pkl")
rf_model = joblib.load("Random_Forest.pkl")
svm_model = joblib.load("Support_Vector_Machine.pkl")
scaler = joblib.load("scaler.pkl")

# ==========================================================
# ROUTES
# ==========================================================
@app.route("/")
def index():
    return render_template("index.html")

# ==========================================================
# LOGIN
# ==========================================================
@app.route("/login", methods=["GET", "POST"])
def login():
    # If a user is already authenticated, pass them directly to predictions
    if "user_id" in session:
        return redirect(url_for("prediction"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            flash("Login Successful!", "success")
            return redirect(url_for("prediction"))
        else:
            flash("Invalid Email or Password", "danger")

    return render_template("login.html")

# ==========================================================
# PREDICTION ROUTE (UPDATED WITH DYNAMIC SUGGESTIONS)
# ==========================================================
@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if "user_id" not in session:
        flash("Please Login First", "danger")
        return redirect(url_for("login"))

    result = None

    if request.method == "POST":
        try:
            # Gather the 7 user inputs directly from the form
            views = int(request.form["views"])
            likes = int(request.form["likes"])
            dislikes = int(request.form["dislikes"])
            comment_count = int(request.form["comment_count"])
            title_length = int(request.form["title_length"])
            publish_hour = int(request.form["publish_hour"])
            category_id = int(request.form["category_id"])

            # Run feature engineering (Generates the 3 remaining columns)
            engagement_rate = (likes + comment_count) / (views + 1)
            like_ratio = likes / (views + 1)
            comment_ratio = comment_count / (views + 1)

            # Create full 10-column array matching your scaler blueprint
            input_data = np.array([[
                views, likes, dislikes, comment_count, 
                engagement_rate, like_ratio, comment_ratio, 
                title_length, publish_hour, category_id
            ]])

            # Scale inputs safely
            input_scaled = scaler.transform(input_data)

            # Model Predictions
            lr_prediction = logistic_model.predict(input_scaled)[0]
            lr_confidence = np.max(logistic_model.predict_proba(input_scaled)) * 100

            # Random Forest Predictions
            rf_prediction = rf_model.predict(input_scaled)[0]
            rf_confidence = np.max(rf_model.predict_proba(input_scaled)) * 100

            # SVM Predictions
            svm_prediction = svm_model.predict(input_scaled)[0]
            svm_confidence = np.max(svm_model.predict_proba(input_scaled)) * 100

            # Find best candidate model choice
            confidences = {
                "Logistic Regression": lr_confidence,
                "Random Forest": rf_confidence,
                "Support Vector Machine": svm_confidence
            }
            best_model = max(confidences, key=confidences.get)
            best_confidence = confidences[best_model]

            if best_model == "Logistic Regression":
                final_prediction = lr_prediction
            elif best_model == "Random Forest":
                final_prediction = rf_prediction
            else:
                final_prediction = svm_prediction

            # Set structural text labels
            is_trending = (final_prediction == 1)
            final_result = "VIDEO IS LIKELY TO TREND" if is_trending else "VIDEO IS NOT LIKELY TO TREND"

            # DYNAMIC SUGGESTIONS GENERATOR ENGINE
            suggestions = []
            if not is_trending:
                # Rule A: Evaluate Time-of-Day Factors
                if not (13 <= publish_hour <= 18):
                    suggestions.append({
                        "title": "Shift Peak Upload Window",
                        "desc": f"Your set hour ({publish_hour}:00) falls outside prime audience traffic periods. Shift your release timeline to between 13:00 and 18:00 (1 PM - 6 PM) to match platform high-velocity indexes."
                    })
                
                # Rule B: Evaluate Engagement Depth Factors
                if engagement_rate < 0.05:
                    suggestions.append({
                        "title": "Amplify Audience Actions",
                        "desc": f"Your current simulated engagement rate ({round(engagement_rate * 100, 2)}%) is below standard thresholds. Use pin-comments, interactive end-screens, or direct question prompts to increase conversation density."
                    })
                
                # Rule C: Evaluate Title Text Length Weights
                if title_length < 30 or title_length > 70:
                    suggestions.append({
                        "title": "Optimize Meta Copywriting",
                        "desc": f"Your title length ({title_length} characters) is non-optimal. Keep string parameters structured tightly between 45 and 65 characters to preserve search indexing values while avoiding layout truncation."
                    })
                
                # Baseline general fallback recommendation safety
                if not suggestions:
                    suggestions.append({
                        "title": "Boost Thumbnail CTR & Velocity",
                        "desc": "The underlying predictive vector weight lacks initial volume. Focus on driving rapid high-velocity initial views via external community shares within the first 60 minutes of your upload."
                    })

            # Formulate full result package object mapping
            result = {
                "is_trending": is_trending,
                "lr_prediction": "Trending Video" if lr_prediction == 1 else "Not Trending",
                "lr_confidence": round(lr_confidence, 2),
                "rf_prediction": "Trending Video" if rf_prediction == 1 else "Not Trending",
                "rf_confidence": round(rf_confidence, 2),
                "svm_prediction": "Trending Video" if svm_prediction == 1 else "Not Trending",
                "svm_confidence": round(svm_confidence, 2),
                "best_model": best_model,
                "best_confidence": round(best_confidence, 2),
                "final_result": final_result,
                "suggestions": suggestions
            }

        except Exception as e:
            print(f"!!! CRITICAL PIPELINE ERROR: {str(e)}")
            flash(f"Pipeline Execution Failure: {str(e)}", "danger")

    return render_template("prediction.html", result=result)

# ==========================================================
# REGISTER
# ==========================================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]
        password = generate_password_hash(request.form["password"])

        conn = get_db_connection()
        try:
            conn.execute(
                "INSERT INTO users(name,email,phone,password) VALUES (?,?,?,?)",
                (name, email, phone, password)
            )
            conn.commit()
            flash("Registration Successful! Please Login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email Already Exists!", "danger")
        finally:
            conn.close()

    return render_template("register.html")

# ==========================================================
# LOGOUT & ABOUT
# ==========================================================
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged Out Successfully!", "info")
    return redirect(url_for("index"))

@app.route("/about")
def about():
    return render_template("about1.html")

if __name__ == "__main__":
    app.run(debug=True)