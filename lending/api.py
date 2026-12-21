"""FastAPI: POST /score -> default probability, risk band, reasons, plain-language explanation."""
from __future__ import annotations

import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .explain import Explainer
from .model import RiskModel

app = FastAPI(title="Loan Risk API", version="2.0.0")
MODEL_PATH = os.environ.get("LENDING_MODEL", "lending_model.joblib")
explainer = Explainer()
_model: RiskModel | None = None


def get_model() -> RiskModel:
    global _model
    if _model is None:
        try:
            _model = RiskModel.load(MODEL_PATH)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, f"model not available ({type(exc).__name__}); run python -m lending.train") from exc
    return _model


class Loan(BaseModel):
    loan_amnt: float = Field(gt=0, le=1_000_000)
    term: str = Field(examples=["36 months"])
    int_rate: float = Field(ge=0, le=100)
    installment: float = Field(gt=0)
    grade: str = Field(pattern="^[A-Ga-g]$")
    emp_length: str | None = None
    home_ownership: str = "RENT"
    annual_inc: float = Field(ge=0)
    verification_status: str = "Not Verified"
    purpose: str = "debt_consolidation"
    dti: float = Field(ge=0, le=1000)
    open_acc: float | None = None
    pub_rec: float | None = None
    revol_bal: float | None = None
    revol_util: float | None = None
    total_acc: float | None = None
    mort_acc: float | None = None
    pub_rec_bankruptcies: float | None = None
    application_type: str = "INDIVIDUAL"
    initial_list_status: str = "w"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "llm": explainer.llm.model if explainer.llm else None}


@app.post("/score")
def score(loan: Loan):
    res = get_model().score(pd.DataFrame([loan.model_dump()]))[0]
    return {**res, **explainer.explain(res)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("lending.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
