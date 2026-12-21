"""Pipeline, honest evaluation, risk bands and reason codes."""
from __future__ import annotations

import hashlib
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, featurize

# Bands on P(default). Documented, adjustable, and checked in tests to be monotonic.
BANDS = ((0.15, "Low"), (0.30, "Medium"), (1.01, "High"))
LABELS = {
    "int_rate": "interest rate", "grade_num": "loan grade", "dti": "debt-to-income ratio", "annual_inc": "annual income",
    "loan_amnt": "loan amount", "term_months": "loan term", "revol_util": "revolving credit utilisation",
    "revol_bal": "revolving balance", "installment": "monthly instalment", "emp_years": "employment length",
    "open_acc": "open accounts", "total_acc": "total accounts", "mort_acc": "mortgage accounts", "pub_rec": "public records",
    "pub_rec_bankruptcies": "bankruptcies", "home_ownership": "home ownership", "verification_status": "income verification",
    "purpose": "loan purpose", "application_type": "application type", "initial_list_status": "listing status",
}


def band(p: float) -> str:
    return next(name for cap, name in BANDS if p < cap)


def _pre(scale: bool) -> ColumnTransformer:
    num = [("imp", SimpleImputer(strategy="median", add_indicator=True))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(num), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL)])


def build(kind: str = "gbm") -> Pipeline:
    """Preprocessing lives INSIDE the pipeline, so imputer/scaler/encoder only ever see training rows."""
    if kind == "logreg":
        return Pipeline([("pre", _pre(True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    return Pipeline([("pre", _pre(False)), ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=250,
                                                                               l2_regularization=1.0, random_state=42))])


def metrics(y, p) -> dict:
    y = np.asarray(y)
    return {"auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4), "base_rate": round(float(y.mean()), 4), "n": int(len(y))}


def temporal_split(X, y, dates, test_frac: float = 0.2):
    """Train on the past, test on the future. Rows must already be date-ordered (load_csv does this)."""
    cut = int(len(X) * (1 - test_frac))
    assert dates.iloc[:cut].max() <= dates.iloc[cut:].min()
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def evaluate(X, y, dates) -> dict:
    Xtr, Xte, ytr, yte = temporal_split(X, y, dates)
    out = {"split": "temporal (train on earlier loans, test on later)", "train_n": len(Xtr), "test_n": len(Xte)}
    for kind in ("logreg", "gbm"):
        m = build(kind).fit(Xtr, ytr)
        out[kind] = metrics(yte, m.predict_proba(Xte)[:, 1])
    out["baseline_grade_only"] = metrics(yte, Xte["grade_num"].fillna(3) / 6)  # how much the model adds over the grade alone
    return out


class RiskModel:
    def __init__(self, pipeline: Pipeline, reference: pd.DataFrame):
        self.pipeline = pipeline
        self.ref = reference  # typical values for what-if explanations

    @classmethod
    def fit(cls, X: pd.DataFrame, y) -> "RiskModel":
        ref = {c: (X[c].median() if c in NUMERIC else X[c].mode().iloc[0]) for c in FEATURES}
        return cls(build("gbm").fit(X, y), pd.DataFrame([ref]))

    def prob_default(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def score(self, raw: pd.DataFrame, top: int = 4) -> list[dict]:
        X = featurize(raw)
        p = self.prob_default(X)
        out = []
        for i in range(len(X)):
            out.append({"prob_default": round(float(p[i]), 4), "risk": band(float(p[i])), "reasons": self._reasons(X.iloc[[i]], float(p[i]), top)})
        return out

    def _reasons(self, row: pd.DataFrame, p: float, top: int) -> list[dict]:
        """Occlusion: set one feature at a time to its typical value and see how the default probability moves."""
        deltas = []
        for c in FEATURES:
            alt = row.copy()
            alt[c] = self.ref[c].iloc[0]
            d = p - float(self.prob_default(alt)[0])
            deltas.append((c, d))
        deltas.sort(key=lambda x: -abs(x[1]))
        return [{"feature": c, "label": LABELS[c], "value": None if pd.isna(row[c].iloc[0]) else (row[c].iloc[0].item() if hasattr(row[c].iloc[0], "item") else row[c].iloc[0]),
                 "effect": "raises risk" if d > 0 else "lowers risk", "delta": round(d, 4)} for c, d in deltas[:top] if abs(d) >= 0.002]

    # integrity-checked persistence (a tampered joblib/pickle can run code on load)
    def save(self, path: str) -> None:
        joblib.dump({"pipeline": self.pipeline, "ref": self.ref}, path)
        open(path + ".sha256", "w").write(_sha(path))

    @classmethod
    def load(cls, path: str) -> "RiskModel":
        side = path + ".sha256"
        if not os.path.exists(side) or open(side).read().strip() != _sha(path):
            raise ValueError("model file missing its .sha256 or does not match; refusing to load")
        d = joblib.load(path)
        return cls(d["pipeline"], d["ref"])


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()
