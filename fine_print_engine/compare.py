"""RAG agent vs ML pipeline on the same contracts: same positive class (clause is NOT fully compliant)."""
import json
import os

import pandas as pd
import requests

from .ml_pipeline import _metrics

GOLD_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "gold_108.csv")


def load_gold108() -> pd.DataFrame:
    g = pd.read_csv(GOLD_CSV)
    g["g_pages"] = g["g_pages"].map(lambda x: json.loads(x) if isinstance(x, str) else [])
    return g


def call_n8n(url: str, pdf: bytes, filename: str, contract_id: str, timeout: int = 900) -> list[dict]:
    """POST the PDF to the n8n webhook; returns the same row schema the Python agent produces."""
    r = requests.post(url, files={"file": (filename, pdf, "application/pdf")}, data={"contract_id": contract_id}, timeout=timeout)
    r.raise_for_status()
    body = r.json()
    if isinstance(body, list):
        body = body[0]
    return body["rows"]


def rag_flag(row: dict) -> bool:
    """RAG says 'deviation' unless the clause is judged Compliant (Unclear / not located go to a reviewer, so they count as flagged)."""
    return row.get("policy_result") != "Compliant"


def rag_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"contract_id": r["contract_id"], "category": r["category"], "rag_flag": rag_flag(r),
                          "rag_policy": r["policy_result"], "rag_risk": r["risk_level"], "rag_pages": r.get("pages", [])} for r in rows])


def score(df: pd.DataFrame, flag_col: str, gold: pd.DataFrame) -> dict | None:
    g = gold.assign(gold_deviation=(gold["g_policy"] != "Compliant").astype(int))
    m = df.merge(g[["contract_id", "category", "gold_deviation"]], on=["contract_id", "category"])
    return _metrics(m["gold_deviation"], m[flag_col].astype(int)) if len(m) else None


def comparison(rag_rows: list[dict], ml_cat: pd.DataFrame, gold: pd.DataFrame):
    """Returns (metrics table, row-level table) over clauses present in both systems AND in the answer key."""
    rt = rag_table(rag_rows)
    m = rt.merge(ml_cat[["contract_id", "category", "flag_logreg", "flag_mlp", "prob_mlp", "clause_id"]], on=["contract_id", "category"])
    g = gold.assign(gold_deviation=(gold["g_policy"] != "Compliant").astype(int))
    m = m.merge(g[["contract_id", "category", "g_policy", "g_risk", "gold_deviation"]], on=["contract_id", "category"])
    if m.empty:
        return pd.DataFrame(), m
    m["all_flag"] = True
    systems = {"RAG agent (n8n + Gemini)": "rag_flag", "ML - Logistic regression": "flag_logreg", "ML - MLP": "flag_mlp", "Reference: flag everything": "all_flag"}
    tbl = pd.DataFrame({k: _metrics(m["gold_deviation"], m[c].astype(int)) for k, c in systems.items()}).T
    return tbl, m
