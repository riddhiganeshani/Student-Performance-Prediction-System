"""
train_model.py
Trains Random Forest classifier & regressor, saves models + metrics JSON.
"""
import os, json, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, r2_score, roc_auc_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH    = "data/student_data.csv"
MODELS_DIR   = "models"
OUTPUTS_DIR  = "outputs"
IMAGES_DIR   = "images"

for d in [MODELS_DIR, OUTPUTS_DIR, IMAGES_DIR]:
    os.makedirs(d, exist_ok=True)


def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Encode gender
    le_gender = LabelEncoder()
    df["gender_enc"] = le_gender.fit_transform(df["gender"])

    # Encode grade
    grade_map = {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4}
    df["grade_enc"] = df["grade"].map(grade_map)

    features = [
        "study_hours", "attendance_pct", "prev_gpa", "quiz_avg",
        "assignment_avg", "participation", "sleep_hours", "stress_level",
        "internet_access", "part_time_job", "family_support",
        "extra_curricular", "gender_enc"
    ]
    return df, features, le_gender


def plot_confusion_matrix(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_feature_importance(importances, features, title, path):
    fi = pd.Series(importances, index=features).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(fi.index, fi.values, color=plt.cm.RdYlGn(fi.values / fi.values.max()))
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_grade_distribution(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    grade_counts = df["grade"].value_counts().reindex(["A", "B", "C", "D", "F"])
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e67e22", "#e74c3c"]
    axes[0].bar(grade_counts.index, grade_counts.values, color=colors)
    axes[0].set_title("Grade Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[1].pie(grade_counts.values, labels=grade_counts.index,
                colors=colors, autopct="%1.1f%%", startangle=140)
    axes[1].set_title("Grade Share", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_correlation_heatmap(df, features, path):
    corr = df[features + ["final_score"]].corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_score_distribution(df, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["final_score"], bins=30, color="#3498db", edgecolor="white", alpha=0.85)
    ax.axvline(df["final_score"].mean(), color="#e74c3c", linewidth=2,
               linestyle="--", label=f'Mean: {df["final_score"].mean():.1f}')
    ax.set_xlabel("Final Score", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Final Score Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_study_vs_score(df, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(df["study_hours"], df["final_score"],
                         c=df["grade_enc"], cmap="RdYlGn", alpha=0.6, s=30)
    plt.colorbar(scatter, ax=ax, label="Grade (0=F … 4=A)")
    ax.set_xlabel("Study Hours / Day", fontsize=12)
    ax.set_ylabel("Final Score", fontsize=12)
    ax.set_title("Study Hours vs Final Score", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def train():
    print("=" * 60)
    print("   STUDENT PERFORMANCE PREDICTION - MODEL TRAINING")
    print("=" * 60)

    # 1. Load data
    df, features, le_gender = load_and_preprocess(DATA_PATH)
    print(f"\n✅ Data loaded: {df.shape}")

    # 2. EDA plots
    print("\n📊 Generating EDA visualisations …")
    plot_grade_distribution(df, f"{IMAGES_DIR}/grade_distribution.png")
    plot_correlation_heatmap(df, features, f"{IMAGES_DIR}/correlation_heatmap.png")
    plot_score_distribution(df, f"{IMAGES_DIR}/score_distribution.png")
    plot_study_vs_score(df, f"{IMAGES_DIR}/study_vs_score.png")

    # 3. Train/test split
    X = df[features]
    y_class  = df["grade_enc"]          # multi-class (0-4)
    y_binary = df["pass_fail"]          # binary
    y_reg    = df["final_score"]        # regression

    X_train, X_test, yc_train, yc_test = train_test_split(X, y_class,  test_size=0.2, random_state=42, stratify=y_class)
    _,       _,      yb_train, yb_test = train_test_split(X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)
    _,       _,      yr_train, yr_test = train_test_split(X, y_reg,    test_size=0.2, random_state=42)

    # 4. Classifiers
    print("\n🤖 Training models …")

    # Random Forest (grade)
    rf_grade = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    rf_grade.fit(X_train, yc_train)
    yc_pred  = rf_grade.predict(X_test)
    grade_acc = accuracy_score(yc_test, yc_pred)
    grade_auc = roc_auc_score(yc_test, rf_grade.predict_proba(X_test), multi_class="ovr")
    print(f"  RF Grade Accuracy : {grade_acc:.4f}  |  AUC: {grade_auc:.4f}")

    # Random Forest (pass/fail)
    rf_pass = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    rf_pass.fit(X_train, yb_train)
    yb_pred  = rf_pass.predict(X_test)
    pass_acc = accuracy_score(yb_test, yb_pred)
    pass_auc = roc_auc_score(yb_test, rf_pass.predict_proba(X_test)[:, 1])
    print(f"  RF Pass/Fail Acc  : {pass_acc:.4f}  |  AUC: {pass_auc:.4f}")

    # Gradient Boosting (pass/fail)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, yb_train)
    gb_acc = accuracy_score(yb_test, gb.predict(X_test))
    print(f"  GradientBoost Acc : {gb_acc:.4f}")

    # Regression (final score)
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train, yr_train)
    yr_pred = rf_reg.predict(X_test)
    mae  = mean_absolute_error(yr_test, yr_pred)
    r2   = r2_score(yr_test, yr_pred)
    print(f"  RF Regressor MAE  : {mae:.2f}  |  R²: {r2:.4f}")

    # 5. Confusion matrices
    print("\n📊 Generating model evaluation plots …")
    grade_labels = ["F", "D", "C", "B", "A"]
    cm_grade = confusion_matrix(yc_test, yc_pred)
    plot_confusion_matrix(cm_grade, grade_labels,
                          "Confusion Matrix – Grade Prediction",
                          f"{IMAGES_DIR}/confusion_matrix_grade.png")

    cm_pass = confusion_matrix(yb_test, yb_pred)
    plot_confusion_matrix(cm_pass, ["Fail", "Pass"],
                          "Confusion Matrix – Pass/Fail",
                          f"{IMAGES_DIR}/confusion_matrix_pass.png")

    # Feature importance
    plot_feature_importance(rf_grade.feature_importances_, features,
                            "Feature Importance – Grade Model",
                            f"{IMAGES_DIR}/feature_importance.png")

    # 6. Save models
    print("\n💾 Saving models …")
    joblib.dump(rf_grade, f"{MODELS_DIR}/rf_grade_model.pkl")
    joblib.dump(rf_pass,  f"{MODELS_DIR}/rf_pass_model.pkl")
    joblib.dump(rf_reg,   f"{MODELS_DIR}/rf_reg_model.pkl")
    joblib.dump(le_gender,f"{MODELS_DIR}/le_gender.pkl")
    print("  Models saved to models/")

    # 7. Save metrics
    metrics = {
        "grade_accuracy": round(grade_acc, 4),
        "grade_auc":      round(grade_auc, 4),
        "pass_accuracy":  round(pass_acc, 4),
        "pass_auc":       round(pass_auc, 4),
        "gb_accuracy":    round(gb_acc, 4),
        "regression_mae": round(float(mae), 4),
        "regression_r2":  round(float(r2), 4),
        "train_samples":  int(len(X_train)),
        "test_samples":   int(len(X_test)),
        "total_features": int(len(features)),
        "grade_report":   classification_report(yc_test, yc_pred,
                                                target_names=grade_labels, output_dict=True)
    }
    with open(f"{OUTPUTS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved → {OUTPUTS_DIR}/metrics.json")

    # 8. Save predictions
    pred_df = X_test.copy()
    pred_df["actual_grade"]     = [grade_labels[i] for i in yc_test]
    pred_df["predicted_grade"]  = [grade_labels[i] for i in yc_pred]
    pred_df["actual_pass"]      = yb_test.values
    pred_df["predicted_pass"]   = yb_pred
    pred_df["predicted_score"]  = yr_pred.round(2)
    pred_df["student_id"]       = df.loc[X_test.index, "student_id"].values
    pred_df.to_csv(f"{OUTPUTS_DIR}/predictions.csv", index=False)
    print(f"  Predictions saved → {OUTPUTS_DIR}/predictions.csv")

    print("\n✅ Training complete!\n")
    return metrics


if __name__ == "__main__":
    train()
