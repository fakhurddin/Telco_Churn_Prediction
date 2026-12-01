"""
Rebuild everything from the raw data, on any OS:

    python run_pipeline.py            # clean -> charts -> train
    python run_pipeline.py --no-eda   # skip the exploratory charts
    python run_pipeline.py --app      # ... then start the app
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("Cleaning the data", "data_cleaning.py"),
    ("Drawing exploratory charts", "eda.py"),
    ("Training and testing the model", "train_model.py"),
]


def main():
    args = set(sys.argv[1:])
    steps = [s for s in STEPS if not ("--no-eda" in args and s[1] == "eda.py")]
    for i, (name, script) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {name}")
        if subprocess.run([sys.executable, os.path.join(ROOT, "src", script)]).returncode != 0:
            sys.exit(f"Stopped: {script} failed.")
    print("\nDone. Start the app with:  streamlit run app.py")
    if "--app" in args:
        subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.join(ROOT, "app.py")])


if __name__ == "__main__":
    main()
