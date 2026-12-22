"""TF-IDF vectorizer and multinomial Naive Bayes, from scratch.

The vectorizer tokenises, builds a vocabulary from document frequencies,
and produces sublinear-TF x IDF features with L2 normalisation. Naive
Bayes then treats those non-negative weights as fractional word counts
with Laplace smoothing -- a common, effective pairing for text.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z][a-z']+")
MAX_BATCH_SIZE = 10_000
MAX_TEXT_CHARS = 50_000


def _validate_texts(texts) -> list:
    texts = list(texts)
    if len(texts) > MAX_BATCH_SIZE:
        raise ValueError(f"batch size is capped at {MAX_BATCH_SIZE}")
    for text in texts:
        if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
            raise ValueError(
                f"each text must be a string of at most {MAX_TEXT_CHARS} characters")
    return texts


def _validate_batch(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] > MAX_BATCH_SIZE:
        raise ValueError(
            f"expected a 2-D batch of at most {MAX_BATCH_SIZE} rows")
    return X


def tokenize(text: str) -> list:
    return TOKEN_PATTERN.findall(text.lower())


class TfidfVectorizer:
    def __init__(self, min_df=3, max_features=4000, sublinear_tf=True):
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf

    def fit(self, texts):
        texts = _validate_texts(texts)
        doc_freq = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        vocab = [w for w, df in doc_freq.items() if df >= self.min_df]
        vocab.sort(key=lambda w: (-doc_freq[w], w))
        vocab = vocab[:self.max_features]
        self.vocabulary_ = {word: i for i, word in enumerate(sorted(vocab))}
        n_docs = len(texts)
        idf = np.zeros(len(self.vocabulary_))
        for word, i in self.vocabulary_.items():
            # Smoothed IDF, as in scikit-learn: log((1+n)/(1+df)) + 1.
            idf[i] = np.log((1 + n_docs) / (1 + doc_freq[word])) + 1.0
        self.idf_ = idf
        return self

    def transform(self, texts):
        texts = _validate_texts(texts)
        X = np.zeros((len(texts), len(self.vocabulary_)))
        for row, text in enumerate(texts):
            counts = Counter(w for w in tokenize(text) if w in self.vocabulary_)
            for word, count in counts.items():
                tf = 1.0 + np.log(count) if self.sublinear_tf and count > 0 else count
                X[row, self.vocabulary_[word]] = tf
        X = X * self.idf_
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

    def get_feature_names(self):
        return [w for w, _ in sorted(self.vocabulary_.items(), key=lambda kv: kv[1])]


class MultinomialNaiveBayes:
    """Multinomial NB over non-negative features, in log space."""

    def __init__(self, alpha=0.1):
        if alpha <= 0:
            raise ValueError("alpha (smoothing) must be positive")
        self.alpha = alpha

    def fit(self, X, y):
        X = _validate_batch(X)
        y = np.asarray(y)
        if (X < 0).any():
            raise ValueError("multinomial NB needs non-negative features")
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        self.class_log_prior_ = []
        self.feature_log_prob_ = []
        for cls in self.classes_:
            X_cls = X[y == cls]
            self.class_log_prior_.append(np.log(len(X_cls) / len(X)))
            smoothed = X_cls.sum(axis=0) + self.alpha
            self.feature_log_prob_.append(
                np.log(smoothed / smoothed.sum()))
        self.class_log_prior_ = np.array(self.class_log_prior_)
        self.feature_log_prob_ = np.array(self.feature_log_prob_)
        return self

    def joint_log_likelihood(self, X):
        X = _validate_batch(X)
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict(self, X):
        return self.classes_[self.joint_log_likelihood(X).argmax(axis=1)]

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        exp = np.exp(jll)
        return exp / exp.sum(axis=1, keepdims=True)

    def top_terms(self, feature_names, n=12):
        """Most spam-indicative and ham-indicative terms by log-odds gap."""
        if list(self.classes_) != [0, 1]:
            raise ValueError("top_terms assumes binary labels 0/1")
        log_odds = self.feature_log_prob_[1] - self.feature_log_prob_[0]
        order = np.argsort(log_odds)
        ham = [{"term": feature_names[i], "log_odds_spam": round(float(log_odds[i]), 3)}
               for i in order[:n]]
        spam = [{"term": feature_names[i], "log_odds_spam": round(float(log_odds[i]), 3)}
                for i in order[::-1][:n]]
        return {"spam": spam, "ham": ham}


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(y_true), 4),
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
