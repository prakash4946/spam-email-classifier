"""Train TF-IDF + Naive Bayes spam classifier; report test metrics.

Usage:  python3 train.py   (writes results.json, prints example scores)
"""
from __future__ import annotations

import json
from pathlib import Path

from src.data import generate_emails, train_test_split
from src.model import (MultinomialNaiveBayes, TfidfVectorizer,
                       classification_metrics)

EXAMPLES = [
    "Congratulations you won a free prize, claim your cash bonus now",
    "Please review the attached report before the meeting on Tuesday",
    "Urgent: verify your account password immediately to claim your gift card",
    "Lunch tomorrow at the usual place? The team calendar is updated",
]


def main() -> dict:
    frame = generate_emails(n=4000, seed=42)
    train, test = train_test_split(frame)
    vectorizer = TfidfVectorizer(min_df=3)
    X_train = vectorizer.fit_transform(train["text"])
    X_test = vectorizer.transform(test["text"])
    model = MultinomialNaiveBayes(alpha=0.1).fit(X_train, train["label"].to_numpy())

    predictions = model.predict(X_test)
    metrics = classification_metrics(test["label"].to_numpy(), predictions)
    # Majority-class baseline for context.
    majority = int(train["label"].mean() >= 0.5)
    baseline = classification_metrics(
        test["label"].to_numpy(), [majority] * len(test))
    example_probs = model.predict_proba(vectorizer.transform(EXAMPLES))[:, 1]

    results = {
        "data": "synthetic template-generated emails (src/data.py, seed=42)",
        "n_total": int(len(frame)), "n_train": int(len(train)), "n_test": int(len(test)),
        "spam_rate_test": round(float(test["label"].mean()), 4),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "test_metrics": metrics,
        "majority_baseline_metrics": baseline,
        "top_terms": model.top_terms(vectorizer.get_feature_names(), n=12),
        "examples": [{"text": t, "spam_probability": round(float(p), 4)}
                     for t, p in zip(EXAMPLES, example_probs)],
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"vocab={results['vocabulary_size']} spam_rate={results['spam_rate_test']:.1%}")
    print(f"accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
          f"recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    print("top spam terms:", ", ".join(t["term"] for t in results["top_terms"]["spam"][:8]))
    print("top ham terms: ", ", ".join(t["term"] for t in results["top_terms"]["ham"][:8]))
    for ex in results["examples"]:
        print(f"  p(spam)={ex['spam_probability']:.3f}  {ex['text'][:60]}")
    print(f"wrote {out.name}")
    return results


if __name__ == "__main__":
    main()
