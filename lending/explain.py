"""Plain-language explanation of a score. Rules write it; an optional LLM may reword it, never change it."""
from __future__ import annotations

import json
from typing import Callable

from .llm import LLMConfig, chat as http_chat

SYSTEM = ("Rewrite this loan risk summary for a borrower in 2-3 plain sentences. Use ONLY the given facts, keep the risk band "
          'and the listed factors, and give no legal, financial or approval advice. Reply with JSON {"text": str}.')


def rule_text(res: dict) -> str:
    base = f"Estimated default risk is {res['prob_default']:.0%}, which falls in the {res['risk']} band."
    up = [r["label"] for r in res["reasons"] if r["effect"] == "raises risk"]
    down = [r["label"] for r in res["reasons"] if r["effect"] == "lowers risk"]
    parts = []
    if up:
        parts.append("Factors raising the estimate: " + ", ".join(up) + ".")
    if down:
        parts.append("Factors lowering it: " + ", ".join(down) + ".")
    return " ".join([base] + parts) + " This is a statistical estimate, not a credit decision."


class Explainer:
    def __init__(self, llm: LLMConfig | None = None, chat_fn: Callable = http_chat):
        self.llm = llm if llm is not None else LLMConfig.from_env()
        self.chat_fn = chat_fn

    def explain(self, res: dict) -> dict:
        text, mode = rule_text(res), "rules"
        if self.llm:
            facts = {"prob_default": res["prob_default"], "risk": res["risk"],
                     "factors": [{"factor": r["label"], "effect": r["effect"]} for r in res["reasons"]]}  # no raw borrower values
            try:
                msg = self.chat_fn(self.llm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(facts)}], None)
                raw = (msg.get("content") or "").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").removeprefix("json").strip()
                cand = str(json.loads(raw)["text"]).strip()[:700]
                if res["risk"].lower() in cand.lower():       # must still state the band
                    text, mode = cand, f"llm:{self.llm.model}"
            except Exception:
                pass
        return {"explanation": text, "mode": mode}
