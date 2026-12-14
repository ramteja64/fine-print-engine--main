"""ML pipeline (ported from ml_fine_print_engine.ipynb): semantic similarity + TF-IDF + pair features -> LogReg / MLP.

Flow
  PDF -> paragraphs -> embed (Legal-BERT, or TF-IDF fallback) -> align each paragraph to the closest of 4 company-standard
  clauses -> 8 pair features + TF-IDF n-grams -> LogisticRegression and MLP -> P(deviation) per paragraph.
Category view (used for comparison with the RAG agent and the answer key): per category, the paragraph most similar to
that standard clause; flagged if P(deviation) >= threshold.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Standard clauses exactly as written in the notebook.
COMPANY_STANDARD = {
    "indemnity": "Each party shall indemnify, defend, and hold harmless the other party from third-party claims arising out of bodily injury, tangible property damage, or willful misconduct.",
    "liability_cap": "In no event shall either party's aggregate liability exceed the total fees paid or payable by Customer in the twelve months preceding the event.",
    "termination": "Either party may terminate this Agreement for cause upon thirty days written notice of a material breach if such breach remains uncured.",
    "auto_renewal": "Following the Initial Term, this Agreement shall renew only upon mutual written agreement of both parties at least thirty days prior to expiration.",
}
STD_KEYS = list(COMPANY_STANDARD)
STD_TEXTS = list(COMPANY_STANDARD.values())
CAT_NAMES = {"indemnity": "Indemnity", "liability_cap": "Limitation of liability", "termination": "Termination", "auto_renewal": "Automatic renewal"}
RED_FLAG_PATTERNS = [r"\bunlimited\b", r"\bwithout limitation\b", r"\bautomatically renew", r"\bnon-refundable\b", r"\bregardless of fault\b",
                     r"\bsole discretion\b", r"\b180 days\b", r"\b90 days\b", r"\bprice increase\b", r"\bnothing in this agreement shall limit\b"]
THRESHOLD = 0.45          # notebook: prob_mlp > 0.45
LEGAL_BERT = "nlpaueb/legal-bert-base-uncased"
PLAYBOOK = Path(__file__).resolve().parent.parent / "data" / "ml_training_playbook.json"


def load_playbook(path=PLAYBOOK) -> pd.DataFrame:
    return pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))


# ------------------------------------------------------------------ parsing
def extract_paragraphs(source) -> list[str]:
    """Same rule as the notebook: split page text on blank lines, keep blocks > 20 chars."""
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        import fitz as pymupdf
    doc = pymupdf.open(stream=source, filetype="pdf") if isinstance(source, (bytes, bytearray)) else pymupdf.open(source)
    out = []
    for page in doc:
        for b in re.split(r"\n\s*\n", page.get_text("text")):
            c = b.replace("\n", " ").strip()
            if len(c) > 20:
                out.append(c)
    return out


# ------------------------------------------------------------------ embedders
class TfidfEmbedder:
    """Offline fallback for Legal-BERT (lexical similarity, not semantic)."""
    name = "TF-IDF cosine (fallback)"

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)

    def sim(self, texts: list[str]) -> np.ndarray:
        m = self.vec.fit_transform(STD_TEXTS + list(texts))
        std, cl = m[: len(STD_TEXTS)], m[len(STD_TEXTS):]
        return (cl @ std.T).toarray()


class LegalBertEmbedder:
    name = "Legal-BERT (" + LEGAL_BERT + ")"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # heavy import, only when used
        self.model = SentenceTransformer(LEGAL_BERT)
        self.std = self.model.encode(STD_TEXTS, normalize_embeddings=True)

    def sim(self, texts: list[str]) -> np.ndarray:
        e = self.model.encode(list(texts), normalize_embeddings=True, batch_size=32)
        return e @ self.std.T


def get_embedder(prefer_bert=True):
    if prefer_bert:
        try:
            return LegalBertEmbedder()
        except Exception:  # noqa: BLE001  (not installed / no network)
            pass
    return TfidfEmbedder()


# ------------------------------------------------------------------ features
def align(paras: list[str], contract_id: str, embedder) -> pd.DataFrame:
    df = pd.DataFrame({"contract_id": contract_id, "clause_id": [f"{contract_id}_{i + 1}" for i in range(len(paras))], "text": paras})
    sim = embedder.sim(paras) if len(paras) else np.zeros((0, 4))
    best = sim.argmax(axis=1) if len(paras) else np.array([], dtype=int)
    df["matched_std_topic"] = [STD_KEYS[i] for i in best]
    df["matched_std_text"] = [STD_TEXTS[i] for i in best]
    df["semantic_sim"] = sim.max(axis=1) if len(paras) else []
    for j, k in enumerate(STD_KEYS):
        df[f"sim_{k}"] = sim[:, j] if len(paras) else []
    return df


def pair_features(a: pd.DataFrame) -> np.ndarray:
    rows = []
    for _, r in a.iterrows():
        inc = set(re.findall(r"\w+", r["text"].lower()))
        std = set(re.findall(r"\w+", r["matched_std_text"].lower()))
        rows.append([r["semantic_sim"], r["sim_indemnity"], r["sim_liability_cap"], r["sim_termination"], r["sim_auto_renewal"],
                     len(inc & std) / max(len(inc | std), 1), len(r["text"]) / max(len(r["matched_std_text"]), 1),
                     sum(1 for p in RED_FLAG_PATTERNS if re.search(p, r["text"].lower()))])
    return np.array(rows, dtype=float)


class MLPipeline:
    def __init__(self, embedder=None):
        self.embedder = embedder or get_embedder()
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=300, stop_words="english")
        self.scaler = StandardScaler()
        self.logreg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        self.mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=0.01, max_iter=500, random_state=42)
        self.trained_on = 0

    def _X(self, aligned, fit=False):
        t = self.tfidf.fit_transform(aligned["text"]) if fit else self.tfidf.transform(aligned["text"])
        p = self.scaler.fit_transform(pair_features(aligned)) if fit else self.scaler.transform(pair_features(aligned))
        return hstack([t, csr_matrix(p)]).tocsr()

    def fit(self, train: pd.DataFrame | None = None, aligned_train: pd.DataFrame | None = None):
        train = load_playbook() if train is None else train
        al = aligned_train if aligned_train is not None else align(train["text"].tolist(), "TRAIN", self.embedder)
        al = al.copy()
        al["label"] = train["label"].values
        self.train_aligned = al
        X, y = self._X(al, fit=True), al["label"].values
        self.logreg.fit(X, y)
        self.mlp.fit(X, y)
        self.trained_on = len(al)
        return self

    def predict_paragraphs(self, paras: list[str], contract_id: str) -> pd.DataFrame:
        al = align(paras, contract_id, self.embedder)
        if al.empty:
            return al.assign(prob_logreg=[], prob_mlp=[], flagged=[])
        X = self._X(al)
        al["prob_logreg"] = self.logreg.predict_proba(X)[:, 1]
        al["prob_mlp"] = self.mlp.predict_proba(X)[:, 1]
        return al

    # category view -----------------------------------------------------------------
    @staticmethod
    def category_view(par: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
        """One row per category: the paragraph most similar to that standard clause and its deviation probabilities."""
        rows = []
        for k in STD_KEYS:
            if par.empty:
                rows.append({"category": CAT_NAMES[k], "std_key": k, "clause_id": None, "similarity": 0.0, "prob_logreg": 0.0, "prob_mlp": 0.0,
                             "flag_logreg": False, "flag_mlp": False, "text": ""})
                continue
            r = par.loc[par[f"sim_{k}"].idxmax()]
            rows.append({"category": CAT_NAMES[k], "std_key": k, "clause_id": r["clause_id"], "similarity": float(r[f"sim_{k}"]),
                         "prob_logreg": float(r["prob_logreg"]), "prob_mlp": float(r["prob_mlp"]),
                         "flag_logreg": bool(r["prob_logreg"] >= threshold), "flag_mlp": bool(r["prob_mlp"] >= threshold), "text": r["text"]})
        out = pd.DataFrame(rows)
        out.insert(0, "contract_id", par["contract_id"].iloc[0] if not par.empty else "")
        return out


# ------------------------------------------------------------------ metrics
def _metrics(y, pred, prob=None) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
         "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
         "f1": float(f1_score(y, pred, zero_division=0)), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
    if prob is not None and len(set(y)) == 2:
        m["roc_auc"] = float(roc_auc_score(y, prob))
    return m


def cross_validate(embedder=None, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Leave-one-out on the 15-clause playbook (features, TF-IDF and scaler are re-fit inside every fold)."""
    train = load_playbook()
    embedder = embedder or get_embedder(prefer_bert=False)
    al_all = align(train["text"].tolist(), "TRAIN", embedder)
    y = train["label"].values
    pl, pm = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in LeaveOneOut().split(train):
        p = MLPipeline(embedder)
        p.fit(train.iloc[tr].reset_index(drop=True), al_all.iloc[tr].reset_index(drop=True))
        a = al_all.iloc[te].reset_index(drop=True)
        X = p._X(a)
        pl[te], pm[te] = p.logreg.predict_proba(X)[:, 1], p.mlp.predict_proba(X)[:, 1]
    rows = {"Logistic regression": _metrics(y, pl >= threshold, pl), "MLP": _metrics(y, pm >= threshold, pm)}
    return pd.DataFrame(rows).T


def gold_positive(gold: pd.DataFrame) -> pd.Series:
    """Positive = not fully compliant (Partially/Non-compliant, incl. absent clauses)."""
    return (gold["g_policy"] != "Compliant").astype(int)


def score_vs_gold(cat_view: pd.DataFrame, gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score category-level flags against the answer key. Returns (metrics per model, row-level merge)."""
    g = gold.copy()
    g["gold_deviation"] = gold_positive(g)
    m = cat_view.merge(g[["contract_id", "category", "g_policy", "g_risk", "g_presence", "gold_deviation"]], on=["contract_id", "category"], how="inner")
    if m.empty:
        return pd.DataFrame(), m
    res = {"Logistic regression": _metrics(m["gold_deviation"], m["flag_logreg"], m["prob_logreg"]),
           "MLP": _metrics(m["gold_deviation"], m["flag_mlp"], m["prob_mlp"])}
    return pd.DataFrame(res).T, m
