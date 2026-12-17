"""Benchmark more models and run the Bayesian and Markov analyses; writes artifacts/metrics/benchmark.json.

    python scripts/benchmark_models.py                 # every part
    python scripts/benchmark_models.py models nlp      # chosen parts: models | nlp | features | dims | bayes | markov

  models    logistic regression (deployed) vs naive Bayes, decision tree, random forests and an MLP neural network,
            all under leave-one-protest-out cross-validation
  nlp       word TF-IDF + logistic regression on raw text vs spaCy lemmas vs NLTK Snowball stems
  features  n-grams a random forest relies on most (feature identification)
  dims      truncated SVD and PCA explained variance (dimensionality reduction)
  bayes     Dirichlet-multinomial posterior of each protest's stance mix
  markov    first-order Markov chain of stance between consecutive posts, with and without campaign posts

Uses the cached embeddings from scripts/train_models.py. The nlp part needs requirements-analysis.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factprotest.config import ARTIFACTS_DIR, CORPUS_DIR  # noqa: E402
from factprotest.ml import benchmark as bm  # noqa: E402
from factprotest.ml.stance import grouped_cv, tfidf_logreg  # noqa: E402

OUT = ARTIFACTS_DIR / "metrics" / "benchmark.json"
PARTS = ["models", "nlp", "features", "dims", "bayes", "markov"]


def load() -> tuple[list[dict[str, Any]], np.ndarray]:
    records = [json.loads(line) for line in (CORPUS_DIR / "opinions.jsonl").open()]
    ids_path = ARTIFACTS_DIR / "opinion_embedding_ids.json"
    if not ids_path.exists() or json.loads(ids_path.read_text()) != [r["id"] for r in records]:
        raise SystemExit("Cached embeddings are missing or stale: run `python scripts/train_models.py stance` first.")
    return records, np.load(ARTIFACTS_DIR / "opinion_embeddings.npy")


def brief(report: dict[str, Any]) -> dict[str, Any]:
    keep = ("accuracy", "macro_f1", "fold_macro_f1_mean", "fold_macro_f1_std", "per_class")
    return {k: report[k] for k in keep if k in report}


def run_models(texts: list[str], vectors: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    candidates = {
        "logreg_tfidf_word+char (deployed)": (tfidf_logreg(), texts),
        "complement_naive_bayes_tfidf": (bm.naive_bayes(), texts),
        "decision_tree_svd100": (bm.decision_tree_svd(), texts),
        "random_forest_svd100": (bm.random_forest_svd(), texts),
        "random_forest_embeddings": (bm.random_forest_embeddings(), vectors),
        "mlp_neural_net_embeddings": (bm.mlp_embeddings(), vectors),
    }
    results = {}
    for name, (model, X) in candidates.items():
        report, _ = grouped_cv(model, X, y, groups)
        results[name] = brief(report)
        print(f"  {name:38s} macro-F1 {report['macro_f1']:.3f}  accuracy {report['accuracy']:.3f}")
    return results


def run_nlp(texts: list[str], y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    import spacy
    from nltk.stem.snowball import SnowballStemmer
    from nltk.tokenize import RegexpTokenizer

    nlp = spacy.blank("en")
    nlp.add_pipe("lemmatizer", config={"mode": "lookup"})
    nlp.initialize()
    lemmas = [" ".join(t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop) for doc in nlp.pipe(texts)]
    tokenizer, stemmer = RegexpTokenizer(r"[a-z]+"), SnowballStemmer("english")
    stems = [" ".join(stemmer.stem(w) for w in tokenizer.tokenize(t.lower())) for t in texts]
    results = {}
    for name, docs in (("raw_text", texts), ("spacy_lemmas_no_stopwords", lemmas), ("nltk_snowball_stems", stems)):
        report, _ = grouped_cv(bm.word_logreg(), docs, y, groups)
        results[name] = brief(report)
        print(f"  {name:38s} macro-F1 {report['macro_f1']:.3f}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", choices=PARTS, help="default: every part")
    args = parser.parse_args()
    args.parts = args.parts or PARTS
    records, vectors = load()
    organic = [i for i, r in enumerate(records) if not r.get("campaign_id")]
    texts = [records[i]["text"] for i in organic]
    y = np.array([records[i]["stance"] for i in organic])
    groups = np.array([records[i]["protest_id"] for i in organic])
    payload: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}
    payload.update({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_labelled": len(organic),
                    "protocol": "leave-one-protest-out cross-validation (10 folds, train on 9 protests, test on the unseen one)"})

    if "models" in args.parts:
        print("models")
        payload["models"] = run_models(texts, vectors[organic], y, groups)
    if "nlp" in args.parts:
        print("nlp preprocessing")
        payload["nlp_preprocessing"] = run_nlp(texts, y, groups)
    if "features" in args.parts:
        payload["random_forest_top_features"] = bm.top_tree_features(texts, y)
        print("top features:", ", ".join(f["term"] for f in payload["random_forest_top_features"][:8]))
    if "dims" in args.parts:
        payload["dimensionality"] = {"tfidf_svd100_explained_variance": bm.svd_explained_variance(texts),
                                     "embedding_pca": bm.pca_summary(vectors[organic])}
        print("dimensionality:", payload["dimensionality"])
    if "bayes" in args.parts:
        by_protest = {}
        for pid in sorted({r["protest_id"] for r in records}, key=int):
            counts = Counter(records[i]["stance"] for i in organic if records[i]["protest_id"] == pid)
            by_protest[str(pid)] = {"title": next(r["protest_title"] for r in records if r["protest_id"] == pid),
                                    **bm.stance_mix_posterior(counts)}
        payload["bayesian_stance_mix"] = {"prior": "Dirichlet(1, 1, 1)", "overall": bm.stance_mix_posterior(Counter(y)),
                                          "by_protest": by_protest}
        print("bayes overall support share:", payload["bayesian_stance_mix"]["overall"]["shares"]["Support"])
    if "markov" in args.parts:
        payload["markov_stance_chain"] = {
            "all_posts": bm.markov_summary(bm.stance_transitions(records)),
            "organic_only": bm.markov_summary(bm.stance_transitions([records[i] for i in organic])),
        }
        for key, summary in payload["markov_stance_chain"].items():
            print(f"markov {key}: persistence lift {summary['persistence_lift']}  "
                  f"independence p={summary['independence_test']['p_value']:.3g}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"wrote {OUT.relative_to(ARTIFACTS_DIR.parent)}")


if __name__ == "__main__":
    main()
