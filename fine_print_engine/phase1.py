"""Phase 1 - pilot evaluation on held-out contracts. Pure functions; the Streamlit tab only displays what they return."""
import json
from pathlib import Path

import pandas as pd

from . import evaluate as ev

SYSTEMS = {"keyword_headings": "Keyword search (headings)", "keyword_anywhere": "Keyword search (anywhere)", "rag_gemini_n8n": "RAG + Gemini agent (n8n)"}
COLS = [("presence_recall", "Clause found (recall)"), ("policy_accuracy", "Policy result correct"),
        ("high_risk_recall_strict", "High-risk clauses caught"), ("page_reference_accuracy", "Cited page correct"),
        ("items_to_reach_90pct_recall", "Findings to open for 90% recall"), ("reviewer_hours_per_contract", "Reviewer hours / contract")]


def load(folder="phase1"):
    d = Path(folder)
    preds = ev.load_predictions([str(d / "agent_rows.jsonl"), str(d / "baseline_rows.jsonl")])
    gold = pd.read_csv(d / "gold.csv", converters={"g_pages": lambda s: json.loads(s)})
    meta = json.loads((d / "meta.json").read_text())
    return preds, gold, meta


def summarise(preds, gold, ids, minutes=5.0, target=0.9):
    s, m = ev.evaluate(preds, gold, ids, target, {k: minutes for k in preds["system"].unique()})
    return s, m


def clause_table(m):
    t = m[["contract_id", "category", "system", "clause_presence", "policy_result", "risk_level", "g_presence", "g_policy", "g_risk"]].copy()
    t["policy_ok"] = t["policy_result"] == t["g_policy"]
    t["system"] = t["system"].map(SYSTEMS)
    return t


def per_category(m, system="rag_gemini_n8n"):
    x = m[m["system"] == system]
    g = x.groupby("category").apply(lambda d: pd.Series({"clauses": len(d), "policy_correct": int((d["policy_result"] == d["g_policy"]).sum())}), include_groups=False)
    g["accuracy"] = g["policy_correct"] / g["clauses"]
    return g
