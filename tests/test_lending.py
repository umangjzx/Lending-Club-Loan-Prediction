import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lending import data, model
from lending.explain import Explainer, rule_text
from lending.llm import LLMConfig

GRADES = list("ABCDEFG")


def synth(n=4000, seed=0):
    """Synthetic loans where default risk truly rises with grade, interest rate and DTI."""
    r = np.random.default_rng(seed)
    g = r.integers(0, 7, n)
    rate = 6 + 2.2 * g + r.normal(0, 1, n)
    dti = np.clip(r.normal(17, 8, n), 0, 60)
    logit = -3.2 + 0.35 * g + 0.04 * (dti - 17) + r.normal(0, 0.4, n)
    default = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    months = pd.date_range("2012-01-01", periods=n, freq="h")
    df = pd.DataFrame({
        "loan_amnt": r.integers(2000, 35000, n), "term": r.choice([" 36 months", " 60 months"], n), "int_rate": rate,
        "installment": r.integers(80, 1200, n), "grade": [GRADES[i] for i in g],
        "emp_length": r.choice(["< 1 year", "3 years", "10+ years", None], n), "home_ownership": r.choice(["RENT", "OWN", "MORTGAGE"], n),
        "annual_inc": r.integers(25000, 150000, n), "verification_status": r.choice(["Verified", "Not Verified"], n),
        "purpose": r.choice(["debt_consolidation", "credit_card", "other"], n), "dti": dti,
        "open_acc": r.integers(2, 25, n), "pub_rec": r.integers(0, 2, n), "revol_bal": r.integers(0, 50000, n),
        "revol_util": r.uniform(0, 100, n), "total_acc": r.integers(4, 50, n), "mort_acc": r.integers(0, 4, n),
        "pub_rec_bankruptcies": r.integers(0, 2, n), "application_type": "INDIVIDUAL", "initial_list_status": r.choice(["w", "f"], n),
    })
    return df, pd.Series(default), pd.Series(months)


@pytest.fixture(scope="module")
def fitted():
    df, y, dates = synth()
    X = data.featurize(df)
    return model.RiskModel.fit(X, y), df, X, y, dates


def test_label_direction_high_probability_means_high_risk(fitted):
    """The original app treated P(Fully Paid) as risk (inverted). Here the score is P(default): worse grade => higher."""
    m, df, *_ = fitted
    good, bad = df.iloc[[0]].copy(), df.iloc[[0]].copy()
    good["grade"], good["int_rate"], good["dti"] = "A", 6.0, 5.0
    bad["grade"], bad["int_rate"], bad["dti"] = "G", 28.0, 45.0
    pg, pb = m.score(good)[0], m.score(bad)[0]
    assert pb["prob_default"] > pg["prob_default"] + 0.1
    assert pg["risk"] == "Low" and pb["risk"] != "Low"


def test_bands_monotonic():
    assert [model.band(p) for p in (0.0, 0.14, 0.15, 0.29, 0.3, 0.99)] == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_temporal_split_never_trains_on_the_future():
    df, y, dates = synth(1000)
    X = data.featurize(df)
    Xtr, Xte, ytr, yte = model.temporal_split(X, y, dates)
    assert dates.iloc[: len(Xtr)].max() <= dates.iloc[len(Xtr):].min() and len(Xtr) + len(Xte) == len(X)


def test_out_of_time_auc_is_reported_and_sane():
    df, y, dates = synth(6000)
    out = model.evaluate(data.featurize(df), y, dates)
    assert out["gbm"]["auc"] > 0.6 and "baseline_grade_only" in out and out["test_n"] == 1200


def test_preprocessing_inside_pipeline_handles_unseen_and_missing(fitted):
    m, df, *_ = fitted
    row = df.iloc[[0]].copy()
    row["purpose"], row["emp_length"], row["revol_util"] = "never_seen_before", None, None
    assert 0 <= m.score(row)[0]["prob_default"] <= 1


def test_featurize_parsing():
    assert data.parse_emp_years("< 1 year") == 0 and data.parse_emp_years("10+ years") == 10 and data.parse_emp_years("4 years") == 4
    assert np.isnan(data.parse_emp_years(float("nan")))
    f = data.featurize(pd.DataFrame([{"term": " 60 months", "grade": "c", "emp_length": "2 years"}]))
    assert f["term_months"].iloc[0] == 60 and f["grade_num"].iloc[0] == 2


def test_reasons_point_the_right_way(fitted):
    m, df, *_ = fitted
    bad = df.iloc[[0]].copy()
    bad["grade"], bad["int_rate"], bad["dti"] = "G", 28.0, 45.0
    reasons = m.score(bad)[0]["reasons"]
    assert reasons and reasons[0]["effect"] == "raises risk"


def test_save_load_integrity(fitted, tmp_path):
    m, df, *_ = fitted
    p = str(tmp_path / "m.joblib")
    m.save(p)
    assert model.RiskModel.load(p).score(df.iloc[[0]])[0]["risk"] in {"Low", "Medium", "High"}
    with open(p, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError):
        model.RiskModel.load(p)


def test_explainer_llm_cannot_change_band_and_gets_no_raw_values():
    res = {"prob_default": 0.41, "risk": "High", "reasons": [{"label": "interest rate", "effect": "raises risk", "value": 27.3}]}
    seen = []

    def fake(cfg, msgs, tools):
        seen.append(msgs[1]["content"])
        return {"content": '{"text": "You are fine, no worries."}'}   # drops the band: must be rejected

    out = Explainer(LLMConfig("http://x", "m"), chat_fn=fake).explain(res)
    assert out["mode"] == "rules" and "High band" in out["explanation"] and "27.3" not in seen[0]

    ok = Explainer(LLMConfig("http://x", "m"), chat_fn=lambda *a: {"content": '{"text": "Risk is in the High band mostly due to the interest rate."}'}).explain(res)
    assert ok["mode"] == "llm:m"


def test_rule_text_disclaims_decision():
    assert "not a credit decision" in rule_text({"prob_default": 0.1, "risk": "Low", "reasons": []})


def test_api(fitted, tmp_path, monkeypatch):
    m, *_ = fitted
    p = str(tmp_path / "m.joblib")
    m.save(p)
    from lending import api
    monkeypatch.setattr(api, "MODEL_PATH", p)
    monkeypatch.setattr(api, "_model", None)
    c = TestClient(api.app)
    body = {"loan_amnt": 15000, "term": "36 months", "int_rate": 12.5, "installment": 500, "grade": "C", "annual_inc": 60000, "dti": 18}
    r = c.post("/score", json=body)
    assert r.status_code == 200 and r.json()["risk"] in {"Low", "Medium", "High"} and "explanation" in r.json()
    assert c.post("/score", json={**body, "grade": "Z"}).status_code == 422


def test_api_503_without_model(tmp_path, monkeypatch):
    from lending import api
    monkeypatch.setattr(api, "MODEL_PATH", str(tmp_path / "nope.joblib"))
    monkeypatch.setattr(api, "_model", None)
    body = {"loan_amnt": 1000, "term": "36 months", "int_rate": 10, "installment": 50, "grade": "B", "annual_inc": 1000, "dti": 5}
    assert TestClient(api.app).post("/score", json=body).status_code == 503
