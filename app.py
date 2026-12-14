"""The Fine Print Engine: RAG agent vs ML pipeline, in one Streamlit app (no n8n needed)."""
import pandas as pd
import streamlit as st

from fine_print_engine import ui_helpers as ui
from fine_print_engine.agent import FinePrintAgent
from fine_print_engine.config import CATEGORIES, GEMINI_FALLBACK_MODEL, GEMINI_MODEL
from fine_print_engine.extract import extract_pages
from fine_print_engine.llm import GeminiLLM
from fine_print_engine.ml_web import DEV_IDS, MLWeb
from fine_print_engine.policy import load_policy
from fine_print_engine.report import to_csv
from fine_print_engine.retrieval import TfidfEmbedder

st.set_page_config(page_title="Fine Print Engine", page_icon="⚖️", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
st.markdown(ui.HERO, unsafe_allow_html=True)
S = st.session_state
S.setdefault("rag_rows", None)
S.setdefault("ml_rows", None)


@st.cache_resource
def get_ml():
    return MLWeb()


def secret_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # noqa: BLE001 - no secrets file locally
        return ""


def cid_from_name(name: str) -> str:
    import re
    m = re.match(r"\s*(C\d{3})", name, re.I)
    return m.group(1).upper() if m else ""


def pdf_pages(upload):
    pages, warns = extract_pages(upload.getvalue())
    for w in warns:
        st.warning(w)
    return pages


t_cmp, t_rag, t_ml = st.tabs(["⚖️ Compare", "🤖 RAG agent", "📈 ML pipeline"])

# ------------------------------------------------------------------ RAG agent
with t_rag:
    st.markdown('<div class="card rag"><h2>🤖 RAG agent (Gemini)</h2><p class="mut">Finds each clause, reads it against the company policy, '
                'quotes the exact words and the page, and says if it deviates. Every quote is checked against the PDF text.</p></div>', unsafe_allow_html=True)
    shared = secret_key()
    if shared:
        st.success("This app has a shared Gemini key. You can also use your own below.")
    own = st.text_input("Your Gemini API key" + (" (optional)" if shared else ""), type="password",
                        help="Free key from aistudio.google.com/apikey. It is used only for this session and is not stored.")
    key = own or shared
    st.markdown('<div class="warn">⚠️ The contract text is sent to Google\'s Gemini API. On the free tier Google may use it to improve its models. '
                'Do not upload confidential contracts. Free keys allow about 5 requests per minute, so a review takes 1 to 2 minutes.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("Contract PDF", type="pdf", key="rag_up")
    cid = c2.text_input("Contract ID", value=cid_from_name(up.name) if up else "", placeholder="e.g. C023", key=f"rag_id_{up.name if up else ''}")
    b1, b2 = st.columns([1, 1])
    run = b1.button("Run RAG agent", type="primary", disabled=not (up and key))
    if b2.button("Load pilot results (C008, C014, C020)"):
        S.rag_rows = ui.load_pilot_rows()
    if not key:
        st.info("Enter a Gemini API key to run the agent, or load the saved pilot results.")
    if run:
        pages = pdf_pages(up)
        if pages:
            bar = st.progress(0.0, text="Starting")
            try:
                llm = GeminiLLM(key, GEMINI_MODEL, GEMINI_FALLBACK_MODEL)
                agent = FinePrintAgent(llm, TfidfEmbedder(), load_policy(), model_name=GEMINI_MODEL)
                S.rag_rows = agent.review_contract(pages, cid or "C000", up.name,
                                                   progress=lambda i, n, m: bar.progress(i / n, text=f"{m} ({i}/{n})"))
                bar.empty()
                if llm.fallback_used:
                    st.info(f"The main model was busy, so {llm.fallback_used} call(s) used the fallback model.")
            except Exception as e:  # noqa: BLE001
                bar.empty()
                st.error(f"The agent could not finish: {e}")
    rows = S.rag_rows
    if rows:
        st.download_button("Download CSV", to_csv(rows), "fine_print_findings.csv", "text/csv")
        for r in rows:
            with st.container():
                st.markdown(f'<div class="card rag"><b>{ui.esc(r["contract_id"])} · {ui.esc(r["category"])}</b> &nbsp; {ui.pol_pill(r["policy_result"])} '
                            f'<span class="pill Other">risk: {ui.esc(r["risk_level"])}</span> '
                            f'<span class="pill Other">{ui.esc(r["clause_presence"])}</span> '
                            f'<span class="mut">pages: {", ".join(map(str, r.get("pages") or [])) or "-"}</span></div>', unsafe_allow_html=True)
                if r.get("deviation") and r["deviation"] != "None":
                    st.markdown(f"**Deviation:** {r['deviation']}")
                if r.get("rationale"):
                    st.markdown(f"**Why:** {r['rationale']}")
                if r.get("recommended_action"):
                    st.markdown(f"**Next step:** {r['recommended_action']}")
                q = str(r.get("verbatim_text") or "").strip()
                if q.replace("-", "").strip():
                    st.caption("Exact words from the contract")
                    st.code(q, language=None, wrap_lines=True)
                if r.get("review_reason"):
                    st.warning(r["review_reason"])

# ------------------------------------------------------------------ ML pipeline
with t_ml:
    st.markdown('<div class="card ml"><h2>📈 ML pipeline (classic machine learning)</h2><p class="mut">Splits the contract into sentences, picks the best passage '
                'for each clause type with a keyword list, turns it into numbers (TF-IDF plus red-flag words) and two trained models, Logistic regression and a small neural net (MLP), '
                'each give the probability that the clause deviates from the standard.</p></div>', unsafe_allow_html=True)
    thr = st.slider("Threshold: flag when P(deviation) is at least", 0.1, 0.9, 0.5, 0.05)
    mu = st.file_uploader("Contract PDF", type="pdf", key="ml_up")
    mid = st.text_input("Contract ID", value=cid_from_name(mu.name) if mu else "", placeholder="e.g. C023", key=f"ml_id_{mu.name if mu else ''}")
    if st.button("Run ML pipeline", type="primary", disabled=not mu):
        pages = pdf_pages(mu)
        if pages:
            with st.spinner("Training on 68 labelled clauses and scoring"):
                S.ml_rows = get_ml().review(mid or "C000", pages, thr)
    rows = S.ml_rows
    if rows:
        if rows[0]["contract_id"] in DEV_IDS:
            st.warning(f"{rows[0]['contract_id']} was used to train these models, so the result is not a fair test. Use an unseen contract.")
        body = "".join(f'<tr><td><b>{ui.esc(r["category"])}</b></td><td>{r["page"] or "-"}</td><td class="n">{r["pLR"]:.2f}</td><td>{ui.flag_pill(r["fLR"])}</td>'
                       f'<td class="n">{r["pMLP"]:.2f}</td><td>{ui.flag_pill(r["fMLP"])}</td><td class="mut">{ui.esc(r["text"][:260])}…</td></tr>' for r in rows)
        st.markdown('<table class="t"><tr><th>Clause</th><th>Page</th><th>P(dev) LogReg</th><th>LogReg</th><th>P(dev) MLP</th><th>MLP</th><th>Passage the models read</th></tr>' + body + '</table>',
                    unsafe_allow_html=True)
        st.caption("The ML gives only a flag and a passage. It cannot say whether a clause exists or why it deviates.")

# ------------------------------------------------------------------ Compare
with t_cmp:
    ready = bool(S.rag_rows and S.ml_rows)
    inc = st.checkbox("Include contracts the ML was trained on", value=False)
    if st.button("⚖️ Compare RAG agent vs ML pipeline", type="primary", disabled=not ready):
        S.compare = True
    if not ready:
        st.info("Run the RAG agent and the ML pipeline on the same contract first. Both buttons are in their tabs.")
    elif S.get("compare"):
        shown, notes, _ = ui.build_comparison(S.rag_rows, S.ml_rows, ui.load_gold(), inc)
        for n in notes:
            st.markdown(f'<div class="warn">{ui.esc(n)}</div>', unsafe_allow_html=True)
        if shown:
            st.markdown(ui.comparison_html(shown), unsafe_allow_html=True)
    st.markdown(ui.pilot_tables_html(), unsafe_allow_html=True)
