"""python -m lending.train [--csv path] [--out lending_model.joblib]  -> temporal evaluation, then fit on all data and save."""
from __future__ import annotations

import argparse
import json
import os

from .data import load_csv
from .model import RiskModel, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.environ.get("LENDING_CLUB_CSV", "lending_club_loan_two.csv"))
    ap.add_argument("--out", default=os.environ.get("LENDING_MODEL", "lending_model.joblib"))
    a = ap.parse_args()
    X, y, dates = load_csv(a.csv)
    print(f"{len(X):,} loans, {dates.min():%Y-%m} to {dates.max():%Y-%m}, default rate {y.mean():.1%}")
    print(json.dumps(evaluate(X, y, dates), indent=2))
    RiskModel.fit(X, y).save(a.out)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
