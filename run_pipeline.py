"""
Run the whole pipeline on any OS (Windows, macOS, Linux):

    python run_pipeline.py            # clean -> charts -> train
    python run_pipeline.py --no-eda   # skip the exploratory charts
    python run_pipeline.py --app      # ... then launch the Streamlit app
"""

import subprocess
import sys

STEPS = [
    ("Cleaning data", "src/data_cleaning.py"),
    ("Exploratory charts", "src/eda.py"),
    ("Training and evaluating the model", "src/train_model.py"),
]


def main():
    args = set(sys.argv[1:])
    steps = [s for s in STEPS if not ("--no-eda" in args and s[1] == "src/eda.py")]
    for i, (name, script) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {name}  ({script})")
        if subprocess.run([sys.executable, script]).returncode != 0:
            sys.exit(f"Stopped: {script} failed.")
    print("\nAll steps finished. Start the app with:  streamlit run app.py")
    if "--app" in args:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    main()
