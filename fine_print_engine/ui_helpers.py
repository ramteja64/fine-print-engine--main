"""HTML snippets and comparison logic for the Streamlit app (kept out of app.py so they can be tested)."""
import html
import json
from pathlib import Path

import pandas as pd

from .ml_web import DEV_IDS

DATA = Path(__file__).resolve().parent.parent / "data"
PHASE1 = Path(__file__).resolve().parent.parent / "phase1"

CSS = """<style>
:root{--rag:#5b5bf0;--rag2:#8b5cf6;--ml:#f59e0b;--ml2:#ef6c00;--ok:#16a34a;--bad:#e11d48;--mut:#6b6a85;--line:#e6e4f5}
.stApp{background:linear-gradient(180deg,#eceafe 0,#f7f6ff 260px,#f4f3ff 100%)}
.block-container{max-width:1180px;padding-top:1.2rem}
.hero{padding:26px 34px 22px;background:linear-gradient(120deg,#4338ca 0%,#7c3aed 55%,#0ea5a4 120%);color:#fff;border-radius:18px;box-shadow:0 4px 18px rgba(67,56,202,.25);margin-bottom:14px}
.hero h1{margin:0;font-size:26px;color:#fff;padding:0}.hero h1 span{opacity:.85;font-weight:400}.hero p{margin:5px 0 0;color:#e0dcff}
.hero .chips{margin-top:12px;display:flex;gap:8px;flex-wrap:wrap}.hero .chips b{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3);padding:3px 11px;border-radius:99px;font-weight:500;font-size:12.5px}
.stTabs [data-baseweb="tab-list"]{gap:6px}.stTabs [data-baseweb="tab"]{background:#fff;border:1px solid var(--line);border-radius:99px;padding:8px 18px;height:auto}
.stTabs [aria-selected="true"]{background:linear-gradient(120deg,var(--rag),var(--rag2));color:#fff!important;border-color:transparent}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 22px;margin:10px 0;box-shadow:0 2px 12px rgba(67,56,202,.06)}
.card.rag{border-top:5px solid var(--rag)}.card.ml{border-top:5px solid var(--ml)}.card.teal{border-top:5px solid #0ea5a4}
.card h2{font-size:18px;margin:0 0 6px;padding:0}.mut{color:var(--mut);font-size:13px}
table.t{border-collapse:separate;border-spacing:0;width:100%;font-size:13px;border:1px solid var(--line);border-radius:12px;overflow:hidden;margin:8px 0}
table.t th,table.t td{padding:9px 11px;border-bottom:1px solid #efeefa;text-align:left;vertical-align:middle}table.t th{background:#f1f0ff;color:#3b3a66}
table.t td.n{text-align:right}
.pill{display:inline-block;padding:2px 11px;border-radius:99px;font-size:12px;font-weight:600}
.pill.Compliant{background:#dcfce7;color:#166534}.pill.Partially{background:#fef3c7;color:#92400e}.pill.Non{background:#ffe4e6;color:#9f1239}.pill.Other{background:#e5e7eb;color:#374151}
.pill.flag{background:#ffe4e6;color:#9f1239}.pill.okp{background:#dcfce7;color:#166534}
.mk{font-weight:800}.mk.y{color:var(--ok)}.mk.x{color:var(--bad)}
.warn{background:#fff8e1;border:1px solid #ffe08a;border-radius:10px;padding:10px 14px;margin:10px 0;font-size:13px}
</style>"""

HERO = ('<div class="hero"><h1>The Fine Print Engine <span>· AI contract risk review</span></h1>'
        '<p>Does a RAG agent read contracts better than a classic ML pipeline? Same contract, same four clauses, same answer key.</p>'
        '<div class="chips"><b>⚖️ Indemnity</b><b>🛡️ Limitation of liability</b><b>🚪 Termination</b><b>🔁 Automatic renewal</b></div></div>')


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def pol_pill(p: str) -> str:
    cls = {"Compliant": "Compliant", "Partially compliant": "Partially", "Non-compliant": "Non"}.get(p, "Other")
    return f'<span class="pill {cls}">{esc(p)}</span>'


def flag_pill(f: bool) -> str:
    return '<span class="pill flag">flagged</span>' if f else '<span class="pill okp">ok</span>'


def mark(ok: bool) -> str:
    return '<span class="mk y">✓</span>' if ok else '<span class="mk x">✗</span>'


def load_gold() -> pd.DataFrame:
    return pd.read_csv(DATA / "gold_108.csv")


def load_pilot_rows() -> list[dict]:
    return [json.loads(l) for l in open(PHASE1 / "agent_rows.jsonl", encoding="utf-8")]


def load_ml_results() -> dict:
    return json.loads((DATA / "ml_results.json").read_text(encoding="utf-8"))


def rag_flag(row: dict) -> bool:
    return row.get("policy_result") != "Compliant"


def build_comparison(rag_rows: list[dict], ml_rows: list[dict], gold: pd.DataFrame, include_trained: bool = False):
    """Returns (shown rows, notes). Pairs the single RAG contract with the single ML contract even if IDs differ."""
    notes = []
    rag_ids = sorted({r["contract_id"] for r in rag_rows})
    ml_ids = sorted({r["contract_id"] for r in ml_rows})
    rag_rows, ml_rows = [dict(r) for r in rag_rows], [dict(r) for r in ml_rows]
    if not set(rag_ids) & set(ml_ids) and len(rag_ids) == 1 and len(ml_ids) == 1:
        use = rag_ids[0] if (gold.contract_id == rag_ids[0]).any() else ml_ids[0]
        notes.append(f"The IDs differ (RAG: {rag_ids[0]}, ML: {ml_ids[0]}). Treated as the same contract and scored as {use}. Make sure that is right.")
        for r in rag_rows + ml_rows:
            r["contract_id"] = use
    rows = []
    for c in ml_rows:
        r = next((x for x in rag_rows if x["contract_id"] == c["contract_id"] and x["category"] == c["category"]), None)
        if r is None:
            continue
        g = gold[(gold.contract_id == c["contract_id"]) & (gold.category == c["category"])]
        g = g.iloc[0] if len(g) else None
        rows.append({"cid": c["contract_id"], "cat": c["category"], "r": r, "rag": rag_flag(r), "lr": c["fLR"], "mlp": c["fMLP"],
                     "g": g, "y": None if g is None else int(g.g_policy != "Compliant")})
    if not rows:
        notes.append(f"The RAG results ({', '.join(rag_ids)}) and ML results ({', '.join(ml_ids)}) are for different contracts. Run the same contract in both tabs.")
    trained = sorted({r["cid"] for r in rows} & set(DEV_IDS))
    if trained:
        notes.append(f"{', '.join(trained)} {'were' if len(trained) > 1 else 'was'} part of the ML training data, so "
                     + ("ML results on it are not independent." if include_trained else "it is left out of the table."))
    shown = [r for r in rows if include_trained or r["cid"] not in DEV_IDS]
    return shown, notes, bool(trained)


def comparison_html(shown: list[dict]) -> str:
    def ok(r, f):
        return "" if r["y"] is None else " " + mark(int(f) == r["y"])
    body = ""
    for r in shown:
        pages = r["r"].get("pages") or []
        ev = (("quote + " if str(r["r"].get("verbatim_text", "")).replace("-", "").strip() else "") + "page " + ", ".join(map(str, pages))
              if pages else ("-" if r["r"].get("clause_presence") == "Present" else esc(r["r"].get("clause_presence"))))
        body += (f'<tr><td>{r["cid"]}</td><td><b>{esc(r["cat"])}</b></td><td>{pol_pill(r["g"].g_policy) if r["g"] is not None else "-"}</td>'
                 f'<td>{pol_pill(r["r"]["policy_result"])}{ok(r, r["rag"])}<div class="mut">risk: {esc(r["r"]["risk_level"])}</div></td>'
                 f'<td>{flag_pill(r["mlp"])}{ok(r, r["mlp"])}</td><td>{flag_pill(r["lr"])}{ok(r, r["lr"])}</td><td class="mut">{ev}</td></tr>')
    sc = [r for r in shown if r["y"] is not None]
    if sc:
        c = lambda k: sum(int(r[k]) == r["y"] for r in sc)  # noqa: E731
        body += (f'<tr style="background:#f1f0ff"><td colspan="3"><b>Judged correctly ({len(sc)} clauses)</b></td><td><b>{c("rag")} / {len(sc)}</b></td>'
                 f'<td><b>{c("mlp")} / {len(sc)}</b></td><td><b>{c("lr")} / {len(sc)}</b></td><td class="mut">verdict, risk, page</td></tr>')
    return ('<table class="t"><tr><th>Contract</th><th>Clause</th><th>Answer key</th><th>🤖 RAG agent</th><th>📈 ML: MLP</th><th>📈 ML: LogReg</th><th>RAG evidence</th></tr>'
            + body + '</table><p class="mut">✓ = the system\'s call (needs attention or fine) matches the answer key. "Flagged" for the ML means needs attention. '
            'The RAG agent also gives the exact verdict, risk level and evidence; the ML gives only a flag. Answer-key labels are provisional and the sample is small.</p>')


def pilot_tables_html() -> str:
    ml = load_ml_results()
    p, b = ml["pilot3"], ml["heldout20"]
    pc = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    t1 = ('<div class="card"><h2>📊 Pilot on 3 unseen contracts (C008, C014, C020): agent vs ML vs keyword search</h2>'
          '<p class="mut">12 clauses. The agent ran on the real PDFs through the n8n prototype, the ML models and keyword searches ran on the same PDFs. Reviewer hours assume 5 minutes per item (an assumption).</p>'
          '<table class="t"><tr><th>System</th><th>Clause found</th><th>Exact verdict right</th><th>Right call (needs attention vs fine)</th><th>High-risk caught</th><th>Right page cited</th><th>Reviewer hours / contract (lower is better)</th></tr>'
          '<tr><td><b>🤖 RAG agent</b></td><td class="n"><b>100%</b></td><td class="n"><b>83%</b></td><td class="n"><b>92%</b></td><td class="n"><b>83%</b></td><td class="n"><b>88%</b></td><td class="n"><b>0.17</b></td></tr>'
          f'<tr><td>📈 ML: MLP neural net</td><td class="n">n/a</td><td class="n">n/a</td><td class="n">{pc(p["MLP"]["call"])}</td><td class="n">{pc(p["MLP"]["high"])}</td><td class="n">{pc(p["MLP"]["page"])}</td><td class="n">{p["MLP"]["hours"]:.2f}</td></tr>'
          f'<tr><td>📈 ML: Logistic regression</td><td class="n">n/a</td><td class="n">n/a</td><td class="n">{pc(p["LR"]["call"])}</td><td class="n">{pc(p["LR"]["high"])}</td><td class="n">{pc(p["LR"]["page"])}</td><td class="n">{p["LR"]["hours"]:.2f}</td></tr>'
          '<tr><td>Keyword anywhere</td><td class="n">100%</td><td class="n">83%</td><td class="n">92%</td><td class="n">83%</td><td class="n">88%</td><td class="n">0.21</td></tr>'
          '<tr><td>Keyword headings only</td><td class="n">62%</td><td class="n">75%</td><td class="n">83%</td><td class="n">83%</td><td class="n">80%</td><td class="n">0.24</td></tr></table>'
          '<p class="mut">n/a = the ML pipeline always returns a passage and only says flagged or ok, so it cannot judge whether a clause exists or give the exact verdict. '
          'Only 12 clauses and provisional answer-key labels, so treat the gaps as indicative.</p></div>')
    t2 = (f'<div class="card"><h2>📈 ML models on {b["contracts"]} more unseen contracts ({b["n"]} clauses)</h2>'
          '<p class="mut">A larger test of the two ML models alone. The RAG agent has not been run on these contracts, so it is not in this table.</p>'
          '<table class="t"><tr><th>ML model</th><th>Right call (needs attention vs fine)</th><th>High-risk caught</th><th>Right page cited</th><th>Reviewer hours / contract</th></tr>'
          f'<tr><td>📈 MLP neural net</td><td class="n">{pc(b["MLP"]["call"])}</td><td class="n">{pc(b["MLP"]["high"])}</td><td class="n">{pc(b["MLP"]["page"])}</td><td class="n">{b["MLP"]["hours"]:.2f}</td></tr>'
          f'<tr><td>📈 Logistic regression</td><td class="n">{pc(b["LR"]["call"])}</td><td class="n">{pc(b["LR"]["high"])}</td><td class="n">{pc(b["LR"]["page"])}</td><td class="n">{b["LR"]["hours"]:.2f}</td></tr></table></div>')
    return t1 + t2
