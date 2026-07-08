"""
main.py
Runs the full pipeline end-to-end: preprocessing -> EDA -> training -> evaluation.

Usage: python main.py
"""
import subprocess
import sys

STEPS = [
    ("Preprocessing", ["python3", "src/preprocessing.py"]),
    ("EDA", ["python3", "notebooks/eda.py"]),
    ("Model training", ["python3", "src/train.py"]),
    ("Model evaluation", ["python3", "src/evaluate.py"]),
]


def main():
    for name, cmd in STEPS:
        print(f"\n{'='*60}\n{name}\n{'='*60}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Step '{name}' failed. Stopping.")
            sys.exit(1)
    print("\nPipeline complete. See reports/ for figures and metrics, "
          "models/ for the trained model.")
    print("Launch the dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
