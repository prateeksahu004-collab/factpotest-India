"""Model benchmark and statistical analyses beyond the deployed stance classifier.

Supervised models: naive Bayes, a decision tree, random forests and a small neural network (MLP) are compared with
the deployed TF-IDF logistic regression under the same leave-one-protest-out protocol (see ``stance.grouped_cv``).
Dimensionality reduction: truncated SVD (latent semantic analysis) compresses the sparse TF-IDF matrix before the
tree models, and PCA summarises how much of the embedding space a few components explain.
Bayesian analysis: a Dirichlet-multinomial posterior over each protest's stance mix, with 95% credible intervals.
Markov model: a first-order Markov chain of stance between consecutive posts on the same protest, tested against
independence with a chi-square test.

The opinion corpus is synthetic (see the model card), so the Bayesian and Markov numbers describe this corpus, not
real public opinion.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from factprotest.ml.stance import LABELS

SEED = 0


def word_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def word_logreg() -> Pipeline:
    """Word-only TF-IDF + logistic regression: the reference for comparing text preprocessing."""
    return Pipeline([("tfidf", word_tfidf()),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=4.0))])


def naive_bayes() -> Pipeline:
    """Complement naive Bayes, the naive Bayes variant suited to imbalanced text classes."""
    return Pipeline([("tfidf", word_tfidf()), ("clf", ComplementNB(alpha=0.5))])


def decision_tree_svd(components: int = 100) -> Pipeline:
    return Pipeline([("tfidf", word_tfidf()), ("svd", TruncatedSVD(n_components=components, random_state=SEED)),
                     ("clf", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=SEED))])


def random_forest_svd(components: int = 100) -> Pipeline:
    return Pipeline([("tfidf", word_tfidf()), ("svd", TruncatedSVD(n_components=components, random_state=SEED)),
                     ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                    class_weight="balanced_subsample", random_state=SEED))])


def random_forest_embeddings() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
                                  random_state=SEED)


def mlp_embeddings() -> Pipeline:
    """A one-hidden-layer neural network on the 384-d bge sentence embeddings."""
    return Pipeline([("scale", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=2000, random_state=SEED))])


def top_tree_features(texts: Sequence[str], y: np.ndarray, top_n: int = 15) -> list[dict[str, Any]]:
    """Feature identification: the n-grams a random forest relies on most (impurity-based importance)."""
    vectorizer = word_tfidf()
    X = vectorizer.fit_transform(texts)
    forest = RandomForestClassifier(n_estimators=600, class_weight="balanced_subsample", random_state=SEED).fit(X, y)
    terms = vectorizer.get_feature_names_out()
    order = np.argsort(forest.feature_importances_)[::-1][:top_n]
    return [{"term": str(terms[i]), "importance": round(float(forest.feature_importances_[i]), 4)} for i in order]


def svd_explained_variance(texts: Sequence[str], components: int = 100) -> float:
    X = word_tfidf().fit_transform(texts)
    svd = TruncatedSVD(n_components=components, random_state=SEED).fit(X)
    return round(float(svd.explained_variance_ratio_.sum()), 4)


def pca_summary(vectors: np.ndarray, target: float = 0.9) -> dict[str, Any]:
    pca = PCA(random_state=SEED).fit(vectors)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return {"dims": int(vectors.shape[1]),
            "components_for_90pct_variance": int(np.searchsorted(cumulative, target) + 1),
            "variance_first_2_components": round(float(cumulative[1]), 4)}


def stance_mix_posterior(counts: dict[str, int], prior: float = 1.0, draws: int = 20000,
                         seed: int = SEED) -> dict[str, Any]:
    """Dirichlet(prior + counts) posterior over the Oppose / Neutral / Support shares.

    Each share's marginal posterior is a Beta distribution, which gives exact 95% credible intervals;
    P(Support share > Oppose share) is estimated from posterior draws.
    """
    alpha = np.array([prior + counts.get(label, 0) for label in LABELS], dtype=float)
    total = alpha.sum()
    shares = {}
    for k, label in enumerate(LABELS):
        lo, hi = stats.beta(alpha[k], total - alpha[k]).ppf([0.025, 0.975])
        shares[label] = {"mean": round(float(alpha[k] / total), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    s, o = LABELS.index("Support"), LABELS.index("Oppose")
    samples = np.random.default_rng(seed).dirichlet(alpha, size=draws)
    return {
        "n": int(sum(counts.get(label, 0) for label in LABELS)),
        "prior": prior,
        "shares": shares,
        "p_support_majority": round(float(stats.beta(alpha[s], total - alpha[s]).sf(0.5)), 4),
        "p_support_gt_oppose": round(float((samples[:, s] > samples[:, o]).mean()), 4),
    }


def stance_transitions(records: Sequence[dict[str, Any]]) -> np.ndarray:
    """Count stance(t) -> stance(t+1) between consecutive posts on the same protest, in time order."""
    counts = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    by_protest: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        by_protest.setdefault(record["protest_id"], []).append(record)
    for posts in by_protest.values():
        ordered = sorted(posts, key=lambda p: datetime.fromisoformat(p["created_at"]))
        sequence = [LABELS.index(p["stance"]) for p in ordered]
        for current, following in zip(sequence, sequence[1:]):
            counts[current, following] += 1
    return counts


def markov_summary(counts: np.ndarray) -> dict[str, Any]:
    """Transition matrix, stationary distribution, persistence lift and a chi-square test of independence."""
    rows = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, rows, out=np.zeros_like(counts, dtype=float), where=rows > 0)
    values, vectors = np.linalg.eig(probs.T)
    stationary = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    stationary = stationary / stationary.sum()
    next_share = counts.sum(axis=0) / counts.sum()
    chi2, p_value, dof, _ = stats.chi2_contingency(counts)
    return {
        "transitions": int(counts.sum()),
        "transition_matrix": {LABELS[i]: {LABELS[j]: round(float(probs[i, j]), 4) for j in range(len(LABELS))}
                              for i in range(len(LABELS))},
        "stationary": {LABELS[i]: round(float(stationary[i]), 4) for i in range(len(LABELS))},
        "persistence_lift": {LABELS[i]: round(float(probs[i, i] / next_share[i]), 3) if next_share[i] else None
                             for i in range(len(LABELS))},
        "independence_test": {"chi2": round(float(chi2), 3), "dof": int(dof), "p_value": float(p_value)},
    }
