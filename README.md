# 🎓 Student Performance Prediction System

> An end-to-end ML system that predicts student grade, pass/fail probability, and generates personalised academic interventions — served via an interactive Flask web dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-green) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange) ![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/Student-Performance-Prediction
cd Student-Performance-Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models & launch web app
python main.py

# 4. Open browser
# http://127.0.0.1:5000
```

---

## 📋 Features

| Feature | Description |
|---------|-------------|
| 🤖 Grade Prediction | Random Forest multi-class A/B/C/D/F classifier |
| ✅ Pass/Fail | Binary classifier with probability |
| 📈 Score Regression | Predicted score (0–100) |
| ⚠️ Risk Alerts | High / Medium / Low risk categorisation |
| 📋 Interventions | Personalised, actionable recommendations |
| 📊 Dashboard | EDA plots, confusion matrices, feature importance |
| 👥 Student Browser | Search, filter, paginate 200 predictions |
| 🔗 REST API | `/api/predict` JSON endpoint |

---

## 🗂️ Project Structure

```
Student-Performance-Prediction/
│
├── data/                   # Generated CSV dataset
│   └── student_data.csv
│
├── src/                    # Python source modules
│   ├── generate_data.py    # Synthetic data generation
│   └── train_model.py      # Model training & evaluation
│
├── models/                 # Saved .pkl model files
│   ├── rf_grade_model.pkl
│   ├── rf_pass_model.pkl
│   ├── rf_reg_model.pkl
│   └── le_gender.pkl
│
├── outputs/                # Metrics JSON + predictions CSV
│   ├── metrics.json
│   └── predictions.csv
│
├── images/                 # Auto-generated EDA plots (PNG)
│   ├── grade_distribution.png
│   ├── score_distribution.png
│   ├── correlation_heatmap.png
│   ├── study_vs_score.png
│   ├── confusion_matrix_grade.png
│   ├── confusion_matrix_pass.png
│   └── feature_importance.png
│
├── templates/              # Flask Jinja2 HTML templates
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── students.html
│   └── about.html
│
├── app.py                  # Flask web application
├── main.py                 # Entry point (train + serve)
├── requirements.txt
└── README.md
```

---

## 🧠 Machine Learning Details

### Features Used (13)
| Feature | Type | Description |
|---------|------|-------------|
| study_hours | Numeric | Daily study hours (0–12) |
| attendance_pct | Numeric | Attendance percentage |
| prev_gpa | Numeric | Previous semester GPA (0–10) |
| quiz_avg | Numeric | Average quiz score |
| assignment_avg | Numeric | Average assignment score |
| participation | Integer | Class participation (0–10) |
| sleep_hours | Numeric | Sleep per night |
| stress_level | Integer | Self-reported stress (1–10) |
| internet_access | Binary | Home internet (0/1) |
| part_time_job | Binary | Has part-time job (0/1) |
| family_support | Integer | Family support level (1–5) |
| extra_curricular | Binary | Extracurricular activities |
| gender_enc | Encoded | Gender label-encoded |

### Models Trained
- **Random Forest Classifier** — 5-class grade (A/B/C/D/F)
- **Random Forest Classifier** — Binary pass/fail
- **Random Forest Regressor** — Predicted score (0–100)
- **Gradient Boosting Classifier** — pass/fail comparison

---

## 🌐 Web Pages

| URL | Page |
|-----|------|
| `/` | Home — overview & metrics |
| `/dashboard` | Analytics — EDA charts, evaluation plots |
| `/predict` | Interactive predictor form |
| `/students` | Searchable student table |
| `/about` | Project info & API docs |
| `/api/predict` | POST JSON prediction endpoint |
| `/api/metrics` | GET model performance metrics |

---

## 🔗 REST API

### POST /api/predict
```json
{
  "study_hours": 6,
  "attendance_pct": 85,
  "prev_gpa": 7.5,
  "quiz_avg": 72,
  "assignment_avg": 78,
  "participation": 6,
  "sleep_hours": 7,
  "stress_level": 4,
  "internet_access": 1,
  "part_time_job": 0,
  "family_support": 4,
  "extra_curricular": 1,
  "gender": "Male"
}
```
**Response:**
```json
{
  "grade": "B",
  "pass": true,
  "score": 73.4,
  "pass_proba": 94.2
}
```

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Grade Accuracy (A-F) | ~85% |
| Grade AUC (OvR) | ~0.97 |
| Pass/Fail Accuracy | ~97% |
| Pass/Fail AUC | ~0.99 |
| Score MAE | ~3.5 pts |
| Score R² | ~0.97 |

---

## 💼 Built For Placements

This project demonstrates:
- ✅ End-to-end ML pipeline (data → model → deployment)
- ✅ Multiple model types (classification + regression)
- ✅ EDA and statistical analysis
- ✅ Web application development
- ✅ REST API design
- ✅ Synthetic data simulation

---

## 📄 License

MIT License. Free to use, modify, and distribute.

---

*Built with ❤️ using Python, scikit-learn, Flask, and Matplotlib*
