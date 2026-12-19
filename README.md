# Spam Email Classifier

A TF-IDF vectorizer and multinomial Naive Bayes classifier, both
implemented from scratch (NumPy + stdlib only, no scikit-learn), with
precision/recall/F1 reporting and the most indicative spam/ham terms.

## Approach

- **Data (synthetic):** 4,000 template-generated emails in
  `src/data.py` -- spam phrases (prizes, urgency, credential phishing),
  ham phrases (meetings, reports, appointments), shared everyday words in
  both classes, and 8% of messages borrowing a phrase from the other class
  so the task is not trivially separable. **No real email is used.**
  Test spam rate: 38.3%.
- **TF-IDF:** lowercase tokenisation, vocabulary from document frequency
  (min_df=3, 149 terms), sublinear term frequency
  `1 + log(count)`, smoothed IDF, L2-normalised rows.
- **Naive Bayes:** multinomial NB over the TF-IDF weights with Laplace
  smoothing (alpha=0.1), computed in log space. The conditional
  independence assumption is wrong for language, but the classifier is
  fast, needs little data, and its term weights are directly inspectable.

## Results (held-out test, n=1000)

| Metric | TF-IDF + Naive Bayes | Majority-class baseline |
|---|---|---|
| Accuracy | 0.9180 | 0.6170 |
| Precision | 0.8680 | 0.0000 |
| Recall | 0.9269 | 0.0000 |
| F1 | 0.8965 | 0.0000 |

Confusion counts: TP=355, FP=54, TN=563, FN=28.
False positives (ham flagged as spam) are usually the costlier error in a
real inbox, which is why precision is reported alongside recall rather
than accuracy alone.

Most spam-indicative terms (log-odds contribution): `bonus` (+2.75), `claim` (+2.75), `cash` (+2.72), `cheap` (+2.70), `pharmacy` (+2.70), `medication` (+2.70), `earn` (+2.69), `working` (+2.69), `been` (+2.60), `selected` (+2.60)

Most ham-indicative terms: `deadline` (-2.99), `project` (-2.99), `booked` (-2.86), `noon` (-2.86), `printed` (-2.79), `agenda` (-2.79), `bring` (-2.79), `folder` (-2.68), `in` (-2.68), `summary` (-2.68)

Example scores:

| p(spam) | Message |
|---|---|
| 0.999 | Congratulations you won a free prize, claim your cash bonus now |
| 0.001 | Please review the attached report before the meeting on Tuesday |
| 0.997 | Urgent: verify your account password immediately to claim your gift card |
| 0.001 | Lunch tomorrow at the usual place? The team calendar is updated |

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests     # unit tests
```

## Limitations

- Synthetic templates have a far smaller, cleaner vocabulary than real
  email: no obfuscation ("fr33"), no HTML/headers/URLs, no attachments,
  no adversarial adaptation. Real-world scores would be lower.
- Unigrams only: "not spam" style negation and phrase order are invisible
  (bigrams would help).
- Naive Bayes probabilities are notoriously overconfident; treat
  p(spam) as a ranking score, not a calibrated probability.
- A production filter also needs sender reputation, authentication
  (SPF/DKIM/DMARC) and user feedback loops -- content is one signal.
