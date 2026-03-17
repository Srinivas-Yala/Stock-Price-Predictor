#!/usr/bin/env python3
"""
run.py
──────
Convenience launcher — start API, dashboard, or both from one command.

Usage
─────
  python run.py api                  # Start FastAPI on :8000
  python run.py dashboard            # Start Streamlit on :8501
  python run.py all                  # Start both (requires two terminals or tmux)
  python run.py train --ticker AAPL  # Train a model
"""

import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
ENV  = {**os.environ, "PYTHONPATH": str(ROOT)}


def run_api():
    print("▶  Starting FastAPI on http://localhost:8000")
    print("   API docs: http://localhost:8000/docs\n")
    subprocess.run(
        ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
        env=ENV,
    )


def run_dashboard():
    print("▶  Starting Streamlit on http://localhost:8501\n")
    subprocess.run(
        ["streamlit", "run", "dashboard/app.py",
         "--server.port", "8501", "--server.address", "0.0.0.0"],
        env=ENV,
    )


def run_train(ticker: str, model: str = "lstm", epochs: int = 50):
    print(f"▶  Training {model.upper()} for {ticker} ({epochs} epochs)\n")
    subprocess.run(
        [
            sys.executable, "-m", "training.train_model",
            "--ticker", ticker, "--model", model, "--epochs", str(epochs),
        ],
        env=ENV,
    )


def main():
    import argparse
    p = argparse.ArgumentParser(description="Stock Predictor launcher")
    p.add_argument("command", choices=["api", "dashboard", "all", "train"])
    p.add_argument("--ticker",  default="AAPL")
    p.add_argument("--model",   default="lstm")
    p.add_argument("--epochs",  default=50, type=int)
    args = p.parse_args()

    if args.command == "api":
        run_api()
    elif args.command == "dashboard":
        run_dashboard()
    elif args.command == "train":
        run_train(args.ticker, args.model, args.epochs)
    elif args.command == "all":
        import threading
        t1 = threading.Thread(target=run_api,       daemon=True)
        t2 = threading.Thread(target=run_dashboard, daemon=True)
        t1.start()
        import time; time.sleep(2)   # let API bind first
        t2.start()
        print("\n✅  Both services are starting …")
        print("   API:       http://localhost:8000/docs")
        print("   Dashboard: http://localhost:8501\n")
        print("   Press Ctrl+C to stop.\n")
        try:
            t1.join(); t2.join()
        except KeyboardInterrupt:
            print("\nShutting down …")


if __name__ == "__main__":
    main()
