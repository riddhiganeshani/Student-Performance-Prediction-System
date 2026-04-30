"""
generate_data.py
Generates synthetic student performance dataset
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1000

def generate_dataset(n=N):
    study_hours     = np.random.normal(5, 2, n).clip(0, 12)
    attendance      = np.random.normal(75, 15, n).clip(30, 100)
    prev_gpa        = np.random.normal(6.5, 1.5, n).clip(0, 10)
    quiz_avg        = np.random.normal(65, 15, n).clip(0, 100)
    assignment_avg  = np.random.normal(70, 12, n).clip(0, 100)
    participation   = np.random.randint(0, 11, n)            # 0-10
    sleep_hours     = np.random.normal(7, 1.2, n).clip(4, 10)
    stress_level    = np.random.randint(1, 11, n)            # 1-10
    gender          = np.random.choice(["Male", "Female", "Other"], n)
    internet_access = np.random.choice([0, 1], n, p=[0.2, 0.8])
    part_time_job   = np.random.choice([0, 1], n, p=[0.7, 0.3])
    family_support  = np.random.choice([1, 2, 3, 4, 5], n)  # 1=low, 5=high
    extra_curricular= np.random.choice([0, 1], n, p=[0.5, 0.5])

    # Final score (weighted formula + noise)
    final_score = (
        study_hours * 2.5 +
        attendance * 0.3 +
        prev_gpa * 5 +
        quiz_avg * 0.25 +
        assignment_avg * 0.2 +
        participation * 0.8 +
        sleep_hours * 1.0 -
        stress_level * 0.5 +
        internet_access * 2 -
        part_time_job * 1.5 +
        family_support * 1.2 +
        extra_curricular * 1 +
        np.random.normal(0, 3, n)
    )

    # Normalise to 0-100
    final_score = (final_score - final_score.min()) / (final_score.max() - final_score.min()) * 100
    final_score = final_score.clip(0, 100)

    grade = pd.cut(
        final_score,
        bins=[0, 40, 55, 70, 85, 100],
        labels=["F", "D", "C", "B", "A"],
        include_lowest=True
    )

    pass_fail = (final_score >= 40).astype(int)

    df = pd.DataFrame({
        "student_id":       [f"STU{str(i+1).zfill(4)}" for i in range(n)],
        "gender":           gender,
        "study_hours":      study_hours.round(2),
        "attendance_pct":   attendance.round(2),
        "prev_gpa":         prev_gpa.round(2),
        "quiz_avg":         quiz_avg.round(2),
        "assignment_avg":   assignment_avg.round(2),
        "participation":    participation,
        "sleep_hours":      sleep_hours.round(2),
        "stress_level":     stress_level,
        "internet_access":  internet_access,
        "part_time_job":    part_time_job,
        "family_support":   family_support,
        "extra_curricular": extra_curricular,
        "final_score":      final_score.round(2),
        "grade":            grade.astype(str),
        "pass_fail":        pass_fail
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/student_data.csv", index=False)
    print(f"Dataset generated: {len(df)} rows → data/student_data.csv")
    print(df.head())
    print("\nGrade distribution:")
    print(df["grade"].value_counts().sort_index())
