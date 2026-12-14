"""Evaluation: keyword baseline vs RAG+Gemini against the 108-row workbook.

The workbook is loaded ONLY here, after predictions are written to disk - never by the agent.
Caveat baked into every report: the workbook labels are provisional (all rows 'Gold_Standard_Ready = N').
"""
import json
import math
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import CATEGORIES

POLICY3 = ["Compliant", "Partially compliant", "Non-compliant"]
PRIORITY = {"High": 4, "Not Found": 3.5, "Needs Review": 3, "Medium": 2, "Low": 1, "Compliant": 0}


# ----------------------------------------------------------------- data
DEMO_DEFAULT = ["C007", "C013", "C027"]   # kept out of scoring; uploaded live in the demo (need the original PDFs)


def make_split(contract_ids, n_dev: int = 7, seed: int = 42, demo=None):
    """Deterministic dev / eval / demo split (default 7 / 17 / 3).
    Tune prompts and retrieval on dev ONLY; report scores on eval ONLY; demo contracts are never scored or tuned on."""
    ids = sorted(contract_ids)
    demo = [d for d in (DEMO_DEFAULT if demo is None else demo) if d in ids]
    rest = [i for i in ids if i not in demo]
    rng = np.random.default_rng(seed)
    dev = sorted(rng.choice(rest, size=n_dev, replace=False).tolist())
    return {"dev": dev, "eval": [i for i in rest if i not in dev], "demo": demo, "seed": seed}


def load_gold(xlsx) -> pd.DataFrame:
    r = pd.read_excel(xlsx, sheet_name="108_Row_Register")
    g = pd.DataFrame({
        "contract_id": r["Contract_ID"], "category": r["Category"],
        "g_presence": r["Final_Clause_Presence"], "g_policy": r["Final_Policy_Result"],
        "g_risk": r["Final_Risk_Level"],
        "g_pages": r["Evidence_PDF_Pages"].astype(str).map(lambda s: [int(x) for x in re.findall(r"\d+", s)]),
    })
    return g


def load_predictions(paths) -> pd.DataFrame:
    rows = []
    for p in ([paths] if isinstance(paths, (str, bytes)) or hasattr(paths, "read") else paths):
        lines = p.read().decode() if hasattr(p, "read") else open(p, encoding="utf-8").read()
        rows += [json.loads(x) for x in lines.splitlines() if x.strip()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- metrics
def _prf(pred_pos, gold_pos):
    tp = int((pred_pos & gold_pos).sum())
    fp = int((pred_pos & ~gold_pos).sum())
    fn = int((~pred_pos & gold_pos).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, fn


def items_to_reach_recall(df: pd.DataFrame, target: float = 0.9, shuffles: int = 200, seed: int = 0) -> float:
    """Expected number of findings a reviewer must open, working top-down by the system's priority, to catch
    `target` of the genuinely high-risk clauses. Ties are broken randomly (expectation over shuffles)."""
    gold_high = (df["g_risk"] == "High").to_numpy()
    need = math.ceil(target * gold_high.sum())
    if need == 0:
        return 0.0
    pri = df["display_label"].map(PRIORITY).fillna(3).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(shuffles):
        order = np.lexsort((rng.random(len(df)), -pri))       # primary: priority desc, tie: random
        cum = np.cumsum(gold_high[order])
        res.append(int(np.searchsorted(cum, need) + 1))
    return float(np.mean(res))


def system_metrics(m: pd.DataFrame, target=0.9, minutes_per_item=5.0, shuffles=200) -> dict:
    gp = m["g_presence"] == "Present"
    pp = m["clause_presence"] == "Present"
    p, r, f, tp, fp, fn = _prf(pp, gp)
    pol_ok = (m["policy_result"] == m["g_policy"])
    gold3 = m["g_policy"].isin(POLICY3)
    macro = f1_score(m.loc[gold3, "g_policy"], m.loc[gold3, "policy_result"].where(m.loc[gold3, "policy_result"].isin(POLICY3), "Unclear"),
                     labels=POLICY3, average="macro", zero_division=0)
    gh = m["g_risk"] == "High"
    ph = m["risk_level"] == "High"
    flagged = m["display_label"].isin(["High", "Needs Review", "Not Found"])
    both = gp & pp
    page_acc = float(np.mean([bool(set(a) & set(b)) for a, b in zip(m.loc[both, "pages"], m.loc[both, "g_pages"])])) if both.any() else float("nan")
    n_contracts = m["contract_id"].nunique()
    items = items_to_reach_recall(m, target, shuffles)
    return {
        "rows": len(m), "contracts": n_contracts,
        "presence_precision": p, "presence_recall": r, "presence_f1": f,
        "policy_accuracy": float(pol_ok.mean()), "policy_macro_f1": float(macro),
        "risk_accuracy": float((m["risk_level"] == m["g_risk"]).mean()),
        "high_risk_recall_strict": float((ph & gh).sum() / max(gh.sum(), 1)),
        "high_risk_precision_strict": float((ph & gh).sum() / max(ph.sum(), 1)),
        "high_risk_recall_flagged": float((flagged & gh).sum() / max(gh.sum(), 1)),
        "pct_rows_flagged": float(flagged.mean()),
        "page_reference_accuracy": page_acc,
        "evidence_verified_rate": float(m["evidence_verified"].mean()) if "evidence_verified" in m else float("nan"),
        f"items_to_reach_{int(target * 100)}pct_recall": items,
        "reviewer_hours_per_contract": items * minutes_per_item / 60 / max(n_contracts, 1),
    }


def evaluate(preds: pd.DataFrame, gold: pd.DataFrame, contract_ids=None, target=0.9,
             minutes_per_item=None, shuffles=200):
    """Returns (summary DataFrame [systems x metrics], merged row-level DataFrame)."""
    minutes_per_item = minutes_per_item or {}
    if contract_ids is not None:
        preds = preds[preds["contract_id"].isin(contract_ids)]
        gold = gold[gold["contract_id"].isin(contract_ids)]
    merged = preds.merge(gold, on=["contract_id", "category"], how="inner")
    out = {}
    for system, m in merged.groupby("system"):
        # score only contracts present in BOTH the predictions and the gold set, all 4 categories
        out[system] = system_metrics(m, target, minutes_per_item.get(system, 5.0), shuffles)
    return pd.DataFrame(out).T, merged


def bootstrap_ci(merged: pd.DataFrame, system: str, metric: str, target=0.9, n=200, seed=1):
    """95% CI by resampling CONTRACTS (rows within a contract are not independent)."""
    m = merged[merged["system"] == system]
    ids = m["contract_id"].unique()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        s = pd.concat([m[m["contract_id"] == i] for i in pick])
        vals.append(system_metrics(s, target, shuffles=20)[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def write_workbook(summary: pd.DataFrame, merged: pd.DataFrame, path: str, split: dict | None = None):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        s = summary.copy()
        s.insert(0, "note", "Gold labels are PROVISIONAL (desk review, pending independent verification).")
        s.to_excel(xw, sheet_name="Summary")
        cols = ["contract_id", "category", "system", "g_presence", "clause_presence", "g_policy", "policy_result",
                "g_risk", "risk_level", "display_label", "pages", "g_pages", "evidence_verified"]
        r = merged[[c for c in cols if c in merged]].copy()
        for c in ("pages", "g_pages"):
            if c in r:
                r[c] = r[c].astype(str)
        r.to_excel(xw, sheet_name="Row_Level", index=False)
        for system, m in merged.groupby("system"):
            pd.crosstab(m["g_policy"], m["policy_result"]).to_excel(xw, sheet_name=f"Confusion_{system}"[:31])
        if split:
            names = ["dev"] * len(split["dev"]) + ["eval"] * len(split["eval"]) + ["demo"] * len(split.get("demo", []))
            pd.DataFrame({"set": names, "contract_id": split["dev"] + split["eval"] + split.get("demo", [])}).to_excel(xw, sheet_name="Split", index=False)
