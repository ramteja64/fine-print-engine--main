"""Loads the ABC policy benchmark and exposes the slice the LLM needs per category."""
import re
from dataclasses import dataclass

from .config import CATEGORIES, POLICY_PATH

_TITLE_TO_CATEGORY = {
    "indemnity": "Indemnity",
    "limitation of liability": "Limitation of liability",
    "termination": "Termination",
    "automatic renewal": "Automatic renewal",
}


@dataclass
class Policy:
    version: str
    general: str            # section 2: interpretation rules
    labels: str             # section 4: label definitions
    by_category: dict       # section 3.x text

    def for_category(self, category: str) -> str:
        """Everything the model needs to judge one category (benchmark + comparison logic + rules)."""
        return (
            f"## General interpretation rules\n{self.general}\n\n"
            f"## Benchmark for: {category}\n{self.by_category[category]}\n\n"
            f"## Label definitions\n{self.labels}"
        )

    def benchmark_line(self, category: str) -> str:
        m = re.search(r"\*\*ABC benchmark position\*\*\s*\n(.+?)(?:\n\n|\Z)", self.by_category[category], re.S)
        return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def _section(text: str, start_pat: str, end_pat: str | None) -> str:
    m = re.search(start_pat, text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    if end_pat:
        e = re.search(end_pat, rest, re.M)
        if e:
            rest = rest[: e.start()]
    return rest.strip()


def load_policy(path=POLICY_PATH) -> Policy:
    text = path.read_text(encoding="utf-8")
    version = (re.search(r"\*\*Version:\*\*\s*([\d.]+)", text) or [None, "unknown"])[1]
    general = _section(text, r"^## 2\. .*$", r"^## 3\. ")
    labels = _section(text, r"^## 4\. .*$", r"^## 5\. ")
    by_cat = {}
    for m in re.finditer(r"^### 3\.\d\s+(.+)$", text, re.M):
        cat = _TITLE_TO_CATEGORY.get(m.group(1).strip().lower())
        if cat:
            body = text[m.end():]
            nxt = re.search(r"^(?:### 3\.\d|## )", body, re.M)
            by_cat[cat] = (body[: nxt.start()] if nxt else body).strip()
    missing = [c for c in CATEGORIES if c not in by_cat]
    if missing or not general or not labels:
        raise ValueError(f"Policy parse failed; missing: {missing or 'general/labels'}")
    return Policy(version=version, general=general, labels=labels, by_category=by_cat)
