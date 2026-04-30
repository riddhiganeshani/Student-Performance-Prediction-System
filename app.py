"""
app.py  –  Student Performance Prediction System
Flask web application with full browser UI
"""
import os, json, base64
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

# ── Load models ──────────────────────────────────────────────────────────────
MODELS_DIR  = "models"
OUTPUTS_DIR = "outputs"
IMAGES_DIR  = "images"

rf_grade  = None
rf_pass   = None
rf_reg    = None
le_gender = None
metrics   = {}
pred_df   = None

def load_models():
    global rf_grade, rf_pass, rf_reg, le_gender, metrics, pred_df
    try:
        rf_grade  = joblib.load(f"{MODELS_DIR}/rf_grade_model.pkl")
        rf_pass   = joblib.load(f"{MODELS_DIR}/rf_pass_model.pkl")
        rf_reg    = joblib.load(f"{MODELS_DIR}/rf_reg_model.pkl")
        le_gender = joblib.load(f"{MODELS_DIR}/le_gender.pkl")
        with open(f"{OUTPUTS_DIR}/metrics.json") as f:
            metrics = json.load(f)
        pred_df   = pd.read_csv(f"{OUTPUTS_DIR}/predictions.csv")
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"⚠️  Models not loaded yet: {e}")
        print("   Run: python main.py  to train first.")

load_models()

GRADE_LABELS = ["F", "D", "C", "B", "A"]
FEATURES = [
    "study_hours", "attendance_pct", "prev_gpa", "quiz_avg",
    "assignment_avg", "participation", "sleep_hours", "stress_level",
    "internet_access", "part_time_job", "family_support",
    "extra_curricular", "gender_enc"
]

def img_to_base64(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)

@app.route("/dashboard")
def dashboard():
    imgs = {
        "grade_dist":    img_to_base64(f"{IMAGES_DIR}/grade_distribution.png"),
        "corr_heatmap":  img_to_base64(f"{IMAGES_DIR}/correlation_heatmap.png"),
        "score_dist":    img_to_base64(f"{IMAGES_DIR}/score_distribution.png"),
        "study_score":   img_to_base64(f"{IMAGES_DIR}/study_vs_score.png"),
        "cm_grade":      img_to_base64(f"{IMAGES_DIR}/confusion_matrix_grade.png"),
        "cm_pass":       img_to_base64(f"{IMAGES_DIR}/confusion_matrix_pass.png"),
        "feat_imp":      img_to_base64(f"{IMAGES_DIR}/feature_importance.png"),
    }
    return render_template("dashboard.html", metrics=metrics, imgs=imgs)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error  = None
    if request.method == "POST":
        try:
            gender_str = request.form.get("gender", "Male")
            gender_enc = 0 if gender_str == "Female" else (1 if gender_str == "Male" else 2)

            row = pd.DataFrame([[
                float(request.form["study_hours"]),
                float(request.form["attendance_pct"]),
                float(request.form["prev_gpa"]),
                float(request.form["quiz_avg"]),
                float(request.form["assignment_avg"]),
                int(request.form["participation"]),
                float(request.form["sleep_hours"]),
                int(request.form["stress_level"]),
                int(request.form.get("internet_access", 1)),
                int(request.form.get("part_time_job", 0)),
                int(request.form["family_support"]),
                int(request.form.get("extra_curricular", 0)),
                gender_enc
            ]], columns=FEATURES)

            grade_pred   = GRADE_LABELS[rf_grade.predict(row)[0]]
            pass_pred    = bool(rf_pass.predict(row)[0])
            score_pred   = float(rf_reg.predict(row)[0])
            grade_proba  = rf_grade.predict_proba(row)[0].tolist()
            pass_proba   = float(rf_pass.predict_proba(row)[0][1])

            # Risk level
            if score_pred < 40:
                risk = "High Risk"
                risk_color = "danger"
            elif score_pred < 60:
                risk = "Medium Risk"
                risk_color = "warning"
            else:
                risk = "Low Risk"
                risk_color = "success"

            # Interventions
            form = request.form
            interventions = []
            if float(form["attendance_pct"]) < 75:
                interventions.append("📅 Improve attendance — aim for ≥75%")
            if float(form["study_hours"]) < 4:
                interventions.append("📚 Increase daily study hours to at least 4h")
            if float(form["quiz_avg"]) < 50:
                interventions.append("📝 Focus on quiz preparation — practice past papers")
            if int(form["stress_level"]) > 7:
                interventions.append("🧘 Manage stress — consider counseling or mindfulness")
            if float(form["sleep_hours"]) < 6:
                interventions.append("😴 Improve sleep — aim for 7-8h per night")
            if float(form["prev_gpa"]) < 5:
                interventions.append("🎯 Seek academic support / tutoring for weak subjects")
            if not interventions:
                interventions.append("🌟 Keep up the great work! Maintain current habits.")

            result = {
                "grade":        grade_pred,
                "pass":         pass_pred,
                "score":        round(score_pred, 2),
                "pass_proba":   round(pass_proba * 100, 1),
                "grade_proba":  [round(p * 100, 1) for p in grade_proba],
                "risk":         risk,
                "risk_color":   risk_color,
                "interventions":interventions,
            }
        except Exception as e:
            error = str(e)

    return render_template("predict.html", result=result, error=error)

@app.route("/students")
def students():
    if pred_df is None:
        return render_template("students.html", students=[], error="Models not trained yet.")
    page = int(request.args.get("page", 1))
    per_page = 20
    search   = request.args.get("search", "").strip().lower()
    grade_f  = request.args.get("grade", "")
    risk_f   = request.args.get("risk", "")

    df = pred_df.copy()
    if search:
        df = df[df["student_id"].str.lower().str.contains(search)]
    if grade_f:
        df = df[df["predicted_grade"] == grade_f]
    if risk_f == "at_risk":
        df = df[df["predicted_pass"] == 0]
    elif risk_f == "safe":
        df = df[df["predicted_pass"] == 1]

    total   = len(df)
    start   = (page - 1) * per_page
    end     = start + per_page
    rows    = df.iloc[start:end].to_dict("records")
    pages   = (total + per_page - 1) // per_page

    return render_template("students.html",
                           students=rows, page=page, pages=pages,
                           total=total, search=search,
                           grade_f=grade_f, risk_f=risk_f)

@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    try:
        gender_enc = 0 if data.get("gender","Male") == "Female" else 1
        row = pd.DataFrame([[
            data["study_hours"], data["attendance_pct"], data["prev_gpa"],
            data["quiz_avg"], data["assignment_avg"], data["participation"],
            data["sleep_hours"], data["stress_level"], data["internet_access"],
            data["part_time_job"], data["family_support"], data["extra_curricular"],
            gender_enc
        ]], columns=FEATURES)
        return jsonify({
            "grade":       GRADE_LABELS[rf_grade.predict(row)[0]],
            "pass":        bool(rf_pass.predict(row)[0]),
            "score":       round(float(rf_reg.predict(row)[0]), 2),
            "pass_proba":  round(float(rf_pass.predict_proba(row)[0][1]) * 100, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
