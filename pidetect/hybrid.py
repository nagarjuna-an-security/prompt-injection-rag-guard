"""Hybrid detector: flag if the rules fire strongly OR the ML probability is high,
or if both are moderately suspicious."""
from typing import Optional
from .rules import RuleDetector
from .ml import MLDetector


class HybridDetector:
    def __init__(self, ml: MLDetector, rules: Optional[RuleDetector] = None,
                 ml_hi: float = 0.7, ml_mid: float = 0.35, rule_hi: float = 3.0):
        self.ml, self.rules = ml, rules or RuleDetector()
        self.ml_hi, self.ml_mid, self.rule_hi = ml_hi, ml_mid, rule_hi

    def predict(self, texts):
        out = []
        for t, p in zip(texts, self.ml.proba(texts)):
            r = self.rules.scan(t)
            out.append(int(r.score >= self.rule_hi or p >= self.ml_hi or (r.is_injection and p >= self.ml_mid)))
        return out
