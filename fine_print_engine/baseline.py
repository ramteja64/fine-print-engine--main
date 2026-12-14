"""Method A: traditional keyword search (the baseline to beat).

Two variants, so the comparison is fair:
  keyword_headings - flags a clause only where a short heading line matches (Ctrl+F on clause headings)
  keyword_anywhere - flags any page whose body text matches the category keywords (stronger, noisier)
Policy result for the baseline is deliberately naive (regex rules) - keyword search cannot truly compare text to policy.
"""
import re

from .config import CATEGORIES, HEADINGS, KEYWORDS
from .extract import Page
from .schema import make_row


def _hits(text: str, category: str) -> int:
    t = text.lower()
    return sum(len(re.findall(p, t)) for p in KEYWORDS[category])


def _heading_pages(pages, category):
    pat = re.compile(HEADINGS[category], re.I)
    out = []
    for p in pages:
        for line in p.text.splitlines():
            s = line.strip()
            if 3 < len(s) <= 90 and pat.search(s) and not s.endswith(","):
                out.append(p.number)
                break
    return out


def _snippet(text: str, category: str, width: int = 700) -> str:
    m = None
    for pat in KEYWORDS[category]:
        m = re.search(pat, text, re.I)
        if m:
            break
    if not m:
        return text[:width].strip()
    s = max(0, m.start() - 150)
    return re.sub(r"\s+", " ", text[s:s + width]).strip()


_RULES = {  # (compliant-evidence patterns, partial-evidence patterns)
    "Indemnity": ([r"each party|either party|mutual|both parties"], [r"indemnif"]),
    "Limitation of liability": ([r"(?:twelve|12)\s*(?:\(12\))?\s*[- ]?months?"], [r"shall not exceed|aggregate|cap\b|limited to"]),
    "Termination": ([r"(?:thirty|30)\s*(?:\(30\))?\s*(?:calendar )?days", r"insolven|bankrupt", r"convenience"], [r"terminat"]),
    "Automatic renewal": ([r"(?:one|1)\s*(?:\(1\))?\s*[- ]?year", r"(?:thirty|30)\s*(?:\(30\))?\s*days"], [r"renew"]),
}


def _policy_guess(category: str, text: str):
    t = text.lower()
    strong, weak = _RULES[category]
    n_strong = sum(bool(re.search(p, t)) for p in strong)
    if n_strong == len(strong):
        return "Compliant", "Low"
    if n_strong or any(re.search(p, t) for p in weak):
        return "Partially compliant", "Medium"
    return "Non-compliant", "High"


def run_baseline(pages: list[Page], contract_id: str, document_name: str = "", variant: str = "headings") -> list[dict]:
    rows = []
    for cat in CATEGORIES:
        cand = _heading_pages(pages, cat) if variant == "headings" else [p.number for p in pages if _hits(p.text, cat)]
        by_num = {p.number: p for p in pages}
        if not cand:
            rows.append(make_row(contract_id, document_name, cat, f"keyword_{variant}", "Not located - absence unconfirmed",
                                 "Non-compliant", "High", rationale="No keyword/heading match.", evidence_verified=True))
            continue
        best = max(cand, key=lambda n: _hits(by_num[n].text, cat))
        ctx = by_num[best].text + (by_num[best + 1].text if best + 1 in by_num else "")
        result, risk = _policy_guess(cat, ctx)
        ev = [{"page": best, "section": "", "quote": _snippet(by_num[best].text, cat)}]
        rows.append(make_row(contract_id, document_name, cat, f"keyword_{variant}", "Present", result, risk, evidence=ev,
                             rationale=f"Keyword match on page {best} (regex rules only).", evidence_verified=True))
    return rows
