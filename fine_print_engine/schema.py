"""One output row per contract x category x system. Same schema for the baseline and the RAG agent."""
from datetime import datetime, timezone


def display_label(presence: str, policy: str, risk: str, evidence_verified: bool) -> str:
    """Maps the three separate judgements onto the proposal's single dashboard label."""
    if presence in ("Absent", "Not located - absence unconfirmed"):
        return "Not Found"
    if presence == "Unclear" or policy == "Unclear" or not evidence_verified:
        return "Needs Review"
    if policy == "Compliant":
        return "Compliant"
    return risk if risk in ("High", "Medium", "Low") else "Needs Review"


def make_row(contract_id, document_name, category, system, presence, policy_result, risk_level,
             evidence=None, deviation="", rationale="", recommended_action="", obligations_summary="",
             confidence="Low", evidence_verified=False, review_reason="", **meta) -> dict:
    evidence = evidence or []
    pages = sorted({int(e["page"]) for e in evidence if e.get("page")})
    return {
        "contract_id": contract_id, "document_name": document_name, "category": category, "system": system,
        "clause_presence": presence, "policy_result": policy_result, "risk_level": risk_level,
        "display_label": display_label(presence, policy_result, risk_level, evidence_verified),
        "pages": pages, "evidence": evidence,
        "verbatim_text": "\n---\n".join(e["quote"] for e in evidence),
        "obligations_summary": obligations_summary, "deviation": deviation, "rationale": rationale,
        "recommended_action": recommended_action, "confidence": confidence,
        "evidence_verified": evidence_verified, "review_reason": review_reason,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **meta,
    }
