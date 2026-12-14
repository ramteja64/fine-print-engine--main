"""ML pipeline used by the web app: keyword retrieval -> TF-IDF + red-flag features -> Logistic regression and MLP.

Steps: (1) split the contract into sentences with page numbers, (2) for each of the 4 clause types pick the best
3-sentence window using a weighted keyword list, (3) turn the passage into TF-IDF + red-flag features,
(4) two models trained on 68 labelled clauses give P(deviation), (5) flag if P >= threshold.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

CATS = ["Indemnity", "Limitation of liability", "Termination", "Automatic renewal"]
LEX = {
    "Indemnity": {"indemnif": 3, "hold harmless": 3, "defend": 1, "third party": 1, "third-party claim": 2},
    "Limitation of liability": {"limitation of liability": 4, "aggregate liability": 3, "shall not exceed": 2, "in no event": 2,
                                "consequential": 2, "liable": 1, "liability": 1, "cap": 1},
    "Termination": {"terminat": 2, "for cause": 2, "for convenience": 3, "material breach": 2, "cure": 2, "written notice": 1, "expire": 1},
    "Automatic renewal": {"automatically renew": 4, "auto-renew": 4, "renew": 2, "renewal": 2, "successive": 2, "evergreen": 3,
                          "non-renewal": 3, "initial term": 1, "extended for": 1},
}
RED = [r"\bunlimited\b", r"\bwithout limitation\b", r"\bautomatically renew", r"\bnon-refundable\b", r"\bregardless of fault\b",
       r"\bsole discretion\b", r"\b(180|90|60) days\b", r"\bprice increase\b", r"\bnothing in this agreement shall limit\b",
       r"\bfor convenience\b", r"\bevergreen\b", r"\bsuccessive\b", r"\bany and all\b", r"\bwhether or not\b", r"\bimmediately\b",
       r"\bat any time\b", r"\bonly upon mutual\b|\bmutual written\b", r"\bthirty \(?30\)? days|\b30 days\b",
       r"\btwelve|\b12 months\b|\b12\) months", r"\beither party\b|\beach party\b|\bmutual"]
DEV_IDS = ["C002", "C003", "C011", "C016", "C017", "C022", "C024"]   # contracts used as ML training data
TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "ml_training_68.json"
_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9(“\"•])")


def sentences(pages) -> list[tuple[int, str]]:
    out = []
    for p in pages:
        text = re.sub(r"\s+", " ", p.text).strip()
        out += [(p.number, s.strip()) for s in _SPLIT.split(text) if len(s.strip()) > 15]
    return out


def lex_score(cat: str, text: str) -> int:
    t = text.lower()
    return sum(w * t.count(k) for k, w in LEX[cat].items())


def retrieve(sents, cat: str, win: int = 3) -> dict:
    if not sents:
        return {"text": "", "sc": 0, "page": None}
    best, bi = -1, 0
    for i in range(len(sents)):
        sc = lex_score(cat, " ".join(s for _, s in sents[i:i + win]))
        if sc > best:
            best, bi = sc, i
    return {"text": " ".join(s for _, s in sents[bi:bi + win])[:900], "sc": best, "page": sents[bi][0]}


def hand(cat: str, text: str, sc: int) -> list[float]:
    tl = text.lower()
    return [sc / 10.0, min(sc, 30) / 30, float(np.log1p(sc)) / 3] + [len(re.findall(p, tl)) for p in RED] + [1.0 if c == cat else 0.0 for c in CATS]


class MLWeb:
    def __init__(self, train=None):
        train = train or json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
        self.vec = TfidfVectorizer(ngram_range=(1, 2), max_features=400, stop_words="english", sublinear_tf=True)
        H = np.array([hand(t["cat"], t["text"], t["sc"]) for t in train])
        self.mu, self.sd = H.mean(0), H.std(0) + 1e-6
        X = self._X([t for t in train], fit=True)
        y = np.array([t["label"] for t in train])
        self.lr = LogisticRegression(class_weight="balanced", max_iter=3000).fit(X, y)
        self.mlp = MLPClassifier((64, 32), alpha=0.01, max_iter=500, random_state=42).fit(X, y)
        self.n_train = len(train)

    def _X(self, items, fit=False):
        texts = [i["text"] for i in items]
        T = self.vec.fit_transform(texts) if fit else self.vec.transform(texts)
        H = (np.array([hand(i["cat"], i["text"], i["sc"]) for i in items]) - self.mu) / self.sd
        return hstack([T, csr_matrix(H)]).tocsr()

    def review(self, contract_id: str, pages, thr: float = 0.5) -> list[dict]:
        return self.review_sents(contract_id, sentences(pages), thr)

    def review_sents(self, contract_id: str, sents, thr: float = 0.5) -> list[dict]:
        items = []
        for cat in CATS:
            r = retrieve(sents, cat)
            items.append({"cat": cat, "text": r["text"], "sc": r["sc"], "page": r["page"]})
        X = self._X(items)
        pl, pm = self.lr.predict_proba(X)[:, 1], self.mlp.predict_proba(X)[:, 1]
        return [{"contract_id": contract_id, "category": it["cat"], "page": it["page"], "text": it["text"],
                 "pLR": float(a), "pMLP": float(b), "fLR": bool(a >= thr), "fMLP": bool(b >= thr)} for it, a, b in zip(items, pl, pm)]
