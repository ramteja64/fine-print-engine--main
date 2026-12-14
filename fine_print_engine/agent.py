"""Method B: the Fine Print Engine agent (RAG + Gemini).

Per category the agent runs a small plan -> retrieve -> analyse -> VERIFY -> (retry | widen) loop:
  1. hybrid-retrieve contract passages (semantic + keyword, neighbour-expanded)
  2. Gemini compares them with the matching ABC policy section -> structured Finding
  3. verify every quote verbatim against the extracted PDF text (and fix page numbers)
  4. if quotes don't verify -> retry once with wider retrieval and a stricter instruction
  5. if the clause wasn't found -> re-read the WHOLE contract before saying 'Absent' (policy rule 7: a search miss
     is not absence); if the contract is too long for that, report 'Not located - absence unconfirmed'
Nothing here reads the ground-truth workbook: labels cannot leak into predictions.
"""
import re

from .config import CATEGORIES, GEMINI_MODEL, PROMPT_VERSION
from .extract import Page, chunk_pages, full_text, norm
from .llm import Finding, build_prompt
from .policy import Policy
from .retrieval import ContractIndex
from .schema import make_row


def verify_evidence(f: Finding, pages: list[Page]):
    """Check each quote appears verbatim in the PDF text. Returns (all_verified, evidence_dicts)."""
    n_pages = {p.number: norm(p.text) for p in pages}
    nums = sorted(n_pages)
    out, ok_all = [], True
    for e in f.evidence:
        segs = [s for s in re.split(r"…|\.\.\.", e.quote) if len(norm(s)) >= 15]
        verified, page = False, e.page
        if segs:
            alone = [n for n in nums if all(norm(x) in n_pages[n] for x in segs)]
            spill = [n for n in nums if n + 1 in n_pages and all(norm(x) in n_pages[n] + " " + n_pages[n + 1] for x in segs)]
            cands = alone or spill                  # prefer a page that holds the whole quote; else a page break
            if cands:
                verified = True
                page = e.page if e.page in cands else cands[0]   # fix wrong citations
        ok_all &= verified
        out.append({"page": page, "section": e.section, "quote": e.quote, "verified": verified})
    return (ok_all and bool(out)), out


def _fmt(chunks) -> str:
    return "\n\n".join(f"--- passage {c.id} ---\n{c.text}" for c in chunks)


class FinePrintAgent:
    def __init__(self, llm, embedder, policy: Policy, k: int = 6, confirm_absence: bool = True,
                 max_full_chars: int = 600_000, model_name: str = GEMINI_MODEL):
        self.llm, self.embedder, self.policy = llm, embedder, policy
        self.k, self.confirm_absence, self.max_full = k, confirm_absence, max_full_chars
        self.model_name = model_name

    def review_contract(self, pages: list[Page], contract_id: str = "C000", document_name: str = "",
                        progress=None) -> list[dict]:
        chunks = chunk_pages(pages)
        index = ContractIndex(chunks, self.embedder)
        doc = full_text(pages)
        rows = []
        for i, cat in enumerate(CATEGORIES):
            if progress:
                progress(i, len(CATEGORIES), f"Analysing {cat}")
            rows.append(self._review_category(cat, index, pages, doc, contract_id, document_name))
        if progress:
            progress(len(CATEGORIES), len(CATEGORIES), "Done")
        return rows

    # ------------------------------------------------------------------
    def _review_category(self, cat, index, pages, doc, cid, dname) -> dict:
        policy_text = self.policy.for_category(cat)
        calls, trail = 0, []
        f, ev, ok, ids = Finding(), [], False, []

        for attempt, k in enumerate((self.k, self.k + 4)):
            chunks, dbg = index.search(cat, k=k)
            ids = dbg["ids"]
            passages = _fmt(chunks) if chunks else "(no passages matched)"
            prompt = build_prompt(cat, policy_text, passages)
            if attempt:
                prompt += ("\n\nNOTE: your previous quotes could not be found verbatim in the document. "
                           "Copy quotes exactly, without paraphrasing, and cite the correct [[PAGE n]].")
            f = self.llm.analyse(prompt)
            calls += 1
            ok, ev = verify_evidence(f, pages)
            trail.append(f"attempt{attempt + 1}:k={k}:{f.clause_presence}:verified={ok}")
            if f.clause_presence != "Present" or ok:
                break

        reason = ""
        if f.clause_presence in ("Absent", "Unclear", "Not located - absence unconfirmed"):
            if self.confirm_absence and len(doc) <= self.max_full:
                f2 = self.llm.analyse(build_prompt(cat, policy_text, doc, full_document=True))
                calls += 1
                ok2, ev2 = verify_evidence(f2, pages)
                trail.append(f"full_doc:{f2.clause_presence}:verified={ok2}")
                if f2.clause_presence != "Present" or ok2:
                    f, ev, ok = f2, ev2, ok2
                if f.clause_presence == "Absent":
                    reason = "Absence concluded from a full-document model pass - human should confirm."
            elif f.clause_presence == "Absent":      # retrieved-only 'Absent' is not allowed by the policy
                f.clause_presence = "Not located - absence unconfirmed"
                reason = "Contract too long for a full-document pass; absence unconfirmed."

        if f.clause_presence in ("Absent", "Not located - absence unconfirmed"):
            if f.clause_presence == "Absent" and f.policy_result in ("Compliant", "Partially compliant"):
                f.policy_result = "Non-compliant"    # policy 3.x: no operative clause => non-compliant
            if f.clause_presence != "Absent":
                f.policy_result, f.risk_level = "Unclear", "Unclear"
            ok = True                                 # nothing to verify
        elif f.clause_presence == "Present" and not ok:
            reason = "Quoted evidence could not be verified verbatim in the PDF text - check the cited page."

        return make_row(
            cid, dname, cat, "rag_gemini", f.clause_presence, f.policy_result, f.risk_level,
            evidence=ev, deviation=f.deviation, rationale=f.rationale, recommended_action=f.recommended_action,
            obligations_summary=f.obligations_summary, confidence=f.confidence, evidence_verified=ok,
            review_reason=reason, model=self.model_name, embedder=self.embedder.name,
            prompt_version=PROMPT_VERSION, policy_version=self.policy.version,
            retrieved_chunk_ids=ids, llm_calls=calls, trail=trail,
        )
