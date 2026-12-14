"""CSV / PDF export of a contract's findings."""
import io
from xml.sax.saxutils import escape

import pandas as pd


def to_csv(rows: list[dict]) -> bytes:
    df = pd.DataFrame(rows)
    cols = ["contract_id", "document_name", "category", "display_label", "clause_presence", "policy_result",
            "risk_level", "pages", "deviation", "rationale", "recommended_action", "verbatim_text",
            "evidence_verified", "review_reason", "confidence", "model", "policy_version", "timestamp"]
    df = df[[c for c in cols if c in df]].copy()
    if "pages" in df:
        df["pages"] = df["pages"].map(lambda p: ", ".join(map(str, p)))
    return df.to_csv(index=False).encode("utf-8-sig")


def to_pdf(rows: list[dict], title: str = "Contract risk review") -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    ss = getSampleStyleSheet()
    colour = {"High": "#b42318", "Medium": "#b54708", "Low": "#027a48", "Compliant": "#027a48",
              "Needs Review": "#175cd3", "Not Found": "#6941c6"}
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=title, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
    P = lambda t, s="BodyText": Paragraph(t, ss[s])  # noqa: E731
    story = [P(escape(title), "Title")]
    if rows:
        story.append(P(f"{escape(str(rows[0].get('document_name', '')))} &middot; {escape(str(rows[0].get('contract_id', '')))}"
                       f" &middot; policy v{escape(str(rows[0].get('policy_version', '')))}"))
    story.append(P("<i>AI-generated decision support. Every finding requires human verification against the PDF.</i>"))
    for r in rows:
        c = colour.get(r["display_label"], "#344054")
        story += [Spacer(1, 10),
                  P(f"{escape(r['category'])} &mdash; <font color='{c}'><b>{escape(r['display_label'])}</b></font> "
                    f"({escape(r['clause_presence'])} / {escape(r['policy_result'])} / risk {escape(r['risk_level'])})", "Heading3")]
        if r.get("verbatim_text"):
            pg = ", ".join(map(str, r["pages"]))
            story.append(P(f"<b>Contract evidence (PDF p. {pg}):</b> <font size=8>{escape(r['verbatim_text'][:1500])}</font>"))
        for lab, key in (("Deviation", "deviation"), ("Rationale", "rationale"), ("Recommended action", "recommended_action"),
                         ("Reviewer flag", "review_reason")):
            if r.get(key):
                story.append(P(f"<b>{lab}:</b> {escape(str(r[key]))}"))
    doc.build(story)
    return buf.getvalue()
