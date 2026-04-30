"""
main.py  –  Student Performance Prediction System
Run this file ONCE to generate data + train models, then run app.py for the web UI.
"""
import os, sys

def main():
    print("=" * 65)
    print("   STUDENT PERFORMANCE PREDICTION SYSTEM")
    print("   Step 1 of 2: Generate Data & Train Models")
    print("=" * 65)

    # 1. Generate dataset
    print("\n[1/3] Generating synthetic student dataset …")
    os.makedirs("data", exist_ok=True)
    from src.generate_data import generate_dataset
    df = generate_dataset()
    df.to_csv("data/student_data.csv", index=False)
    print(f"  ✅ Dataset: {len(df)} rows → data/student_data.csv")

    # 2. Train models
    print("\n[2/3] Training ML models …")
    from src.train_model import train
    metrics = train()

    # 3. Launch web app
    print("\n[3/3] Launching web application …")
    print("\n" + "=" * 65)
    print("  ✅ Training complete!")
    print("  🌐 Open your browser at:  http://127.0.0.1:5000")
    print("  Press  Ctrl + C  to stop the server.")
    print("=" * 65 + "\n")

    from app import app
    app.run(debug=False, port=5000, host="0.0.0.0")


if __name__ == "__main__":
    main()
