"""One entry point for everything.

    python run.py dashboard            start the website (trains the delay models first if needed)
    python run.py check                check data/ and print a summary of the dataset
    python run.py train                (re)train the delay models only
    python run.py data [N] [DAYS]      regenerate the synthetic dataset (default 1000 flights, 1 day)
    python run.py experiments [e1 ...] run the experiments for the report (optional, a few minutes)
    python run.py test                 run the unit tests
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("OMP_NUM_THREADS", "1")       # avoids slow-downs from parallel sklearn threads
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

EXPERIMENTS = {
    "e1": "exp1_prediction.py", "e2": "exp2_decisions.py", "e3": "exp3_sensitivity.py",
    "e4": "exp4_solvers.py", "e5": "exp5_decision_tuning.py", "e6": "exp6_ablation.py",
}


def main(argv):
    cmd = argv[0] if argv else "help"
    if cmd == "dashboard":
        return subprocess.call([sys.executable, str(ROOT / "dashboard" / "server.py"), *argv[1:]])
    if cmd == "check":
        from ffp import dataset
        print(dataset.summary())
        return 0
    if cmd == "train":
        from common import trained_models
        trained_models(cache=False)
        print("Saved results/models.pkl")
        return 0
    if cmd == "data":
        from ffp.synth import generate_dataset
        from ffp import dataset
        n = int(argv[1]) if len(argv) > 1 else 1000
        days = int(argv[2]) if len(argv) > 2 else 1
        generate_dataset(ROOT / "data", n, days)
        print(f"Wrote synthetic data/flights.csv, airports.csv, aircraft.csv\n{dataset.summary()}")
        return 0
    if cmd == "experiments":
        names = argv[1:] or list(EXPERIMENTS)
        for name in names:
            script = EXPERIMENTS.get(name.lower())
            if script is None:
                print(f"unknown experiment {name}; choose from {list(EXPERIMENTS)}")
                return 1
            print(f"\n=== {name}: {script} ===", flush=True)
            rc = subprocess.call([sys.executable, script], cwd=ROOT / "experiments")
            if rc:
                return rc
        return 0
    if cmd == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT)
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
