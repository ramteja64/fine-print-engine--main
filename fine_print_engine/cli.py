"""Command line: run the baseline / RAG agent over a folder of PDFs, then evaluate.

  python -m fine_print_engine.cli split    --gold GT.xlsx                      -> splits.json (7 dev / 17 eval / 3 demo)
  python -m fine_print_engine.cli run      --pdf-dir contracts --system rag_gemini --set dev  --gold GT.xlsx --out preds_rag_dev.jsonl
  python -m fine_print_engine.cli run      --pdf-dir contracts --system keyword_headings --set eval --gold GT.xlsx --out preds_kw.jsonl
  python -m fine_print_engine.cli evaluate --pred preds_kw.jsonl preds_rag.jsonl --gold GT.xlsx --set eval --out eval.xlsx
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from . import evaluate as ev
from .baseline import run_baseline
from .extract import extract_pages


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def id_map_from_workbook(xlsx) -> dict:
    """slug(document name / source file) -> contract id. Uses names only, never labels."""
    m = {}
    r = pd.read_excel(xlsx, sheet_name="108_Row_Register")[["Contract_ID", "Document_Name"]].drop_duplicates()
    for cid, name in r.itertuples(index=False):
        m[_slug(name)] = cid
    try:
        d = pd.read_excel(xlsx, sheet_name="Document_Register")
        for cid, src in zip(d["Contract_ID"], d["Source_Files"]):
            m[_slug(Path(str(src)).stem)] = cid
    except Exception:  # noqa: BLE001
        pass
    return m


def resolve_id(pdf: Path, idmap: dict):
    mt = re.match(r"(C\d{3})", pdf.stem, re.I)
    if mt:
        return mt.group(1).upper()
    s = _slug(pdf.stem)
    for k, cid in idmap.items():
        if k and (k in s or s in k):
            return cid
    return None


def build_agent():
    from .agent import FinePrintAgent
    from .llm import GeminiLLM
    from .policy import load_policy
    from .retrieval import GeminiEmbedder
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY first.")
    return FinePrintAgent(GeminiLLM(key), GeminiEmbedder(key), load_policy())


def cmd_split(a):
    ids = pd.read_excel(a.gold, sheet_name="108_Row_Register")["Contract_ID"].unique().tolist()
    sp = ev.make_split(ids, a.n_dev, a.seed)
    Path(a.out).write_text(json.dumps(sp, indent=2))
    print(f"dev={sp['dev']}\ndemo={sp['demo']}\neval={len(sp['eval'])} contracts -> {a.out}")


def cmd_run(a):
    idmap = id_map_from_workbook(a.gold) if a.gold else {}
    allowed = None
    if a.set:
        allowed = set(json.loads(Path(a.splits).read_text())[a.set])
    agent = build_agent() if a.system == "rag_gemini" else None
    out = open(a.out, "a", encoding="utf-8")
    for pdf in sorted(Path(a.pdf_dir).glob("*.pdf")):
        cid = resolve_id(pdf, idmap)
        if cid is None or (allowed is not None and cid not in allowed):
            if cid is None:
                print(f"skip (cannot map to a contract id; rename to C0xx.pdf): {pdf.name}")
            continue
        pages, warn = extract_pages(str(pdf))
        for w in warn:
            print(f"[{cid}] WARNING: {w}")
        if a.system == "rag_gemini":
            rows = agent.review_contract(pages, cid, pdf.stem)
        else:
            rows = run_baseline(pages, cid, pdf.stem, a.system.replace("keyword_", ""))
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        out.flush()
        print(f"[{cid}] {pdf.name}: " + ", ".join(f"{r['category']}={r['display_label']}" for r in rows))


def cmd_evaluate(a):
    gold = ev.load_gold(a.gold)
    preds = ev.load_predictions(a.pred)
    ids = json.loads(Path(a.splits).read_text())[a.set] if a.set else None
    summary, merged = ev.evaluate(preds, gold, ids, a.target, minutes_per_item=None)
    if summary.empty:
        sys.exit("No overlap between predictions and the chosen contract set (check --set and contract ids).")
    pd.set_option("display.width", 200)
    print(summary.T.round(3).to_string())
    ev.write_workbook(summary, merged, a.out, json.loads(Path(a.splits).read_text()) if a.set else None)
    print(f"\nWorkbook -> {a.out}\nNOTE: gold labels are provisional until independently verified.")


def main():
    ap = argparse.ArgumentParser(prog="fine_print_engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--gold", required=True); s.add_argument("--n-dev", type=int, default=7)
    s.add_argument("--seed", type=int, default=42); s.add_argument("--out", default="splits.json"); s.set_defaults(f=cmd_split)
    r = sub.add_parser("run"); r.add_argument("--pdf-dir", required=True)
    r.add_argument("--system", choices=["rag_gemini", "keyword_headings", "keyword_anywhere"], required=True)
    r.add_argument("--set", choices=["dev", "eval", "demo"]); r.add_argument("--splits", default="splits.json")
    r.add_argument("--gold", help="workbook, used ONLY to map file names to contract ids")
    r.add_argument("--out", required=True); r.set_defaults(f=cmd_run)
    e = sub.add_parser("evaluate"); e.add_argument("--pred", nargs="+", required=True); e.add_argument("--gold", required=True)
    e.add_argument("--set", choices=["dev", "eval"], default="eval"); e.add_argument("--splits", default="splits.json")
    e.add_argument("--target", type=float, default=0.9); e.add_argument("--out", default="evaluation_results.xlsx")
    e.set_defaults(f=cmd_evaluate)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
