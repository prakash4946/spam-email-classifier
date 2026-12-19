"""Synthetic email corpus: template-generated spam and ham messages.

Messages are assembled from class-typical phrases plus shared everyday
vocabulary, so some words (``account``, ``today``, ``please``) appear in
both classes and the classifier must weigh evidence rather than memorise
a single keyword. Synthetic data -- no real email is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPAM_PHRASES = [
    "you have won a free prize", "claim your cash bonus now",
    "limited time offer act now", "make money fast from home",
    "your account has been selected", "click here to verify your password",
    "guaranteed income no experience needed", "cheap medication online pharmacy",
    "winner winner congratulations you won", "risk free investment returns",
    "urgent your payment is pending", "double your bitcoin today",
    "free gift card waiting for you", "lowest price guaranteed buy now",
    "you are our lucky winner", "earn cash working from home",
    "special discount only for you", "confirm your bank details immediately",
]
HAM_PHRASES = [
    "the meeting is moved to tuesday", "please review the attached report",
    "lunch tomorrow at the usual place", "your flight itinerary is confirmed",
    "the project deadline is next friday", "thanks for sending the document",
    "can we reschedule our call", "the quarterly budget review is ready",
    "happy birthday hope you have a great day", "the package will arrive on monday",
    "please update the shared calendar", "the invoice for last month is attached",
    "our team lunch is booked for noon", "the report summary is in the folder",
    "see you at the workshop next week", "your appointment is confirmed for friday",
    "the kids soccer practice moved to sunday", "please bring the printed agenda",
]
SHARED_WORDS = [
    "please", "today", "account", "update", "important", "message",
    "thank", "you", "team", "online", "service", "information",
]
FILLER = [
    "regards", "best wishes", "let me know", "as discussed", "for your reference",
    "hope this helps", "kind regards", "many thanks",
]


def _make_message(rng, phrases, n_phrases):
    chosen = rng.choice(phrases, size=n_phrases, replace=True)
    parts = list(chosen)
    if rng.random() < 0.55:
        parts.append(" ".join(rng.choice(SHARED_WORDS, size=rng.integers(1, 4))))
    if rng.random() < 0.4:
        parts.append(str(rng.choice(FILLER)))
    rng.shuffle(parts)
    return ". ".join(parts)


def generate_emails(n: int = 4000, seed: int = 42, spam_rate: float = 0.38):
    """Generate ``n`` labelled synthetic emails (1 = spam, 0 = ham)."""
    if n < 200:
        raise ValueError("n must be at least 200")
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < spam_rate).astype(int)
    texts = []
    for label in labels:
        phrases = SPAM_PHRASES if label == 1 else HAM_PHRASES
        # 8% of messages borrow a phrase from the other class: real spam
        # mimics ham and vice versa, so the task is not trivially separable.
        if rng.random() < 0.08:
            phrases = HAM_PHRASES if label == 1 else SPAM_PHRASES
        texts.append(_make_message(rng, phrases, int(rng.integers(2, 5))))
    return pd.DataFrame({"text": texts, "label": labels})


def train_test_split(frame, test_frac=0.25, seed=9):
    """Stratified split by label."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for _, group in frame.groupby("label"):
        idx = rng.permutation(group.index.to_numpy())
        cut = int(len(idx) * test_frac)
        test_idx.extend(idx[:cut]); train_idx.extend(idx[cut:])
    train = frame.loc[train_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    test = frame.loc[test_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    return train, test
