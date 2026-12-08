"""ML detector: word + char TF-IDF features with logistic regression."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from .normalize import normalize


class MLDetector:
    def __init__(self, threshold: float = 0.5, C: float = 4.0):
        self.threshold = threshold
        self.pipe = Pipeline([
            ("tfidf", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
            ])),
            ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
        ])

    def fit(self, texts, labels):
        self.pipe.fit([normalize(t) for t in texts], labels)
        return self

    def proba(self, texts):
        return self.pipe.predict_proba([normalize(t) for t in texts])[:, 1]

    def predict(self, texts):
        return (self.proba(texts) >= self.threshold).astype(int).tolist()
