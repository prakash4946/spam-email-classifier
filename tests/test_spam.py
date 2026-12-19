import unittest

import numpy as np

from src.data import generate_emails, train_test_split
from src.model import (MultinomialNaiveBayes, TfidfVectorizer,
                       classification_metrics, tokenize)


class TestData(unittest.TestCase):
    def test_corpus_balance_and_split(self):
        frame = generate_emails(1000, seed=1)
        self.assertTrue(0.25 < frame["label"].mean() < 0.5)
        train, test = train_test_split(frame)
        self.assertEqual(len(train) + len(test), 1000)
        self.assertAlmostEqual(train["label"].mean(), test["label"].mean(), delta=0.03)


class TestVectorizer(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Win FREE Cash!! now"), ["win", "free", "cash", "now"])

    def test_idf_downweights_common_words(self):
        texts = ["common rare", "common other", "common words here", "common again"]
        vec = TfidfVectorizer(min_df=1).fit(texts)
        self.assertLess(vec.idf_[vec.vocabulary_["common"]],
                        vec.idf_[vec.vocabulary_["rare"]])

    def test_rows_are_unit_norm(self):
        vec = TfidfVectorizer(min_df=1)
        X = vec.fit_transform(["free prize now", "meeting on tuesday", "free meeting"])
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-8)

    def test_unseen_words_ignored(self):
        vec = TfidfVectorizer(min_df=1).fit(["hello world"])
        X = vec.transform(["hello unseenword"])
        self.assertEqual(X.shape[1], 2)


class TestNaiveBayes(unittest.TestCase):
    def test_learns_obvious_signal(self):
        texts = (["free cash prize winner"] * 20 + ["meeting report tuesday"] * 20)
        y = np.array([1] * 20 + [0] * 20)
        vec = TfidfVectorizer(min_df=1)
        model = MultinomialNaiveBayes().fit(vec.fit_transform(texts), y)
        pred = model.predict(vec.transform(["free prize", "tuesday meeting"]))
        np.testing.assert_array_equal(pred, [1, 0])
        terms = model.top_terms(vec.get_feature_names(), n=2)
        self.assertIn(terms["spam"][0]["term"], {"free", "cash", "prize", "winner"})

    def test_metrics(self):
        m = classification_metrics([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
