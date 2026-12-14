"""Shared constants: categories, retrieval queries, keyword patterns, model names."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "data" / "ABC_Corporation_Contract_Review_Policy.md"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
PROMPT_VERSION = "v1.0"

# Category names match the ground-truth workbook exactly.
CATEGORIES = ["Indemnity", "Limitation of liability", "Termination", "Automatic renewal"]

# Semantic retrieval queries (several per category: wording varies a lot across contracts).
QUERIES = {
    "Indemnity": [
        "Who is responsible for indemnifying, defending and holding harmless the other party against third-party claims, losses and damages?",
        "indemnification obligations triggered by negligence, wilful misconduct, breach, or intellectual property infringement",
        "procedure for notice of a claim, control of defence and settlement of indemnified claims",
    ],
    "Limitation of liability": [
        "maximum aggregate liability of a party shall not exceed an amount equal to fees paid or payable",
        "no party shall be liable for consequential, indirect, incidental or punitive damages or lost profits",
        "exceptions to the limitation of liability: fraud, wilful misconduct, confidentiality, indemnity obligations",
    ],
    "Termination": [
        "either party may terminate this agreement for material breach if not cured within a number of days after written notice",
        "termination upon insolvency, bankruptcy or winding up of a party",
        "termination for convenience on prior written notice; term of the agreement and effect of termination",
    ],
    "Automatic renewal": [
        "this agreement automatically renews for successive renewal terms unless a party gives written notice of non-renewal",
        "initial term and renewal term, notice period required to prevent renewal of the agreement",
    ],
}

# Regex patterns used (a) as the lexical half of hybrid retrieval, (b) by the keyword baseline.
KEYWORDS = {
    "Indemnity": [r"indemnif", r"indemnit", r"hold harmless", r"\bdefend\b"],
    "Limitation of liability": [
        r"limitation(?:s)? (?:of|on) liability", r"liability (?:shall|will|is) (?:not )?(?:exceed|limited)",
        r"aggregate liability", r"maximum (?:aggregate )?liability", r"total (?:aggregate )?liability",
        r"consequential", r"in no event shall .{0,80}liable", r"cap on liability",
    ],
    "Termination": [r"terminat", r"material breach", r"cure period", r"insolven", r"bankrupt"],
    "Automatic renewal": [
        r"automatic(?:ally)? (?:renew|extend)", r"auto-?renew", r"renew(?:s|ed|al)? (?:for|automatically)",
        r"successive .{0,40}(?:term|period)", r"non-?renewal", r"\brenewal (?:term|period)",
    ],
}

# Heading-style patterns for the baseline ("keyword search for clause headings").
HEADINGS = {
    "Indemnity": r"indemnif|indemnit",
    "Limitation of liability": r"limitation(?:s)? (?:of|on) liability|limits? of liability|liability limit",
    "Termination": r"terminat",
    "Automatic renewal": r"renewal|auto-?renew|term and renewal|term of (?:the )?agreement",
}

LABELS_PRESENCE = ["Present", "Absent", "Unclear", "Not located - absence unconfirmed"]
LABELS_POLICY = ["Compliant", "Partially compliant", "Non-compliant", "Not applicable", "Unclear"]
LABELS_RISK = ["High", "Medium", "Low", "Unclear"]
