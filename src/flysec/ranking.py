"""One tied-score ordering for all frozen operating points and ranking metrics."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .io_utils import FlySecError


@dataclass
class ScoreRanking:
    thresholds: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    positives: int
    negatives: int
    auc: float | None
    ap: float | None

    @classmethod
    def create(cls, y, scores):
        y, scores = np.asarray(y), np.asarray(scores)
        if (scores.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all()
                or not np.isin(y, [0, 1]).all()):
            raise FlySecError("Ranking needs aligned binary labels and finite scores")
        order = np.argsort(-scores, kind="stable")
        ranked = scores[order]
        ends = (np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked)-1]
                if len(ranked) else np.empty(0, dtype=np.int64))
        tp = np.r_[0, np.cumsum(y[order] == 1)[ends]]
        fp = np.r_[0, np.cumsum(y[order] == 0)[ends]]
        thresholds = np.r_[np.inf, ranked[ends]]
        positives, negatives = int(tp[-1]), int(fp[-1])
        auc = ap = None
        if positives and negatives:
            tpr, fpr = tp / positives, fp / negatives
            # Equivalent to the untampered empirical ROC/PR curves. Preserve
            # ties as a group: their internal ordering must not inflate AUC.
            auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * .5))
            precision = tp[1:] / (tp[1:] + fp[1:])
            ap = float(np.sum((np.diff(tpr) * precision)[::-1]))
        return cls(thresholds, tp, fp, positives, negatives, auc, ap)

    def choose(self, target_fpr: float) -> float:
        if not self.positives or not self.negatives:
            raise FlySecError("Threshold selection needs both classes and finite scores")
        valid = np.flatnonzero(self.fp / self.negatives <= target_fpr + 1e-12)
        best = valid[np.lexsort((self.thresholds[valid], -self.fp[valid], self.tp[valid]))[-1]]
        return float(np.nextafter(1.0, np.inf) if best == 0 else self.thresholds[best])

    def metrics(self, threshold: float, *, challenge: bool = False) -> dict:
        # thresholds[1:] decreases; include all rows equal to the cutoff.
        idx = int(np.searchsorted(-self.thresholds[1:], -threshold, side="right"))
        tp, fp = int(self.tp[idx]), int(self.fp[idx])
        tn, fn = self.negatives - fp, self.positives - tp
        total = self.positives + self.negatives
        interval = None
        if self.negatives:
            interval = {
                "lower": 0.0 if fp == 0 else float(beta.ppf(.025, fp, self.negatives-fp+1)),
                "upper": 1.0 if fp == self.negatives else float(beta.ppf(.975, fp+1, self.negatives-fp)),
                "method": "Clopper-Pearson 95%; assumes independent benign samples"}
        result = {"samples": total, "benign": self.negatives, "malicious": self.positives,
                  "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                  "precision": tp/(tp+fp) if tp+fp else None,
                  "recall": tp/self.positives if self.positives else None,
                  "false_positive_rate": fp/self.negatives if self.negatives else None,
                  "false_positive_rate_interval": interval,
                  "accuracy": (tp+tn)/total if total else None,
                  "roc_auc": self.auc, "average_precision": self.ap, "threshold": threshold}
        if challenge:
            for key in ("precision", "accuracy", "roc_auc", "average_precision", "false_positive_rate", "false_positive_rate_interval"):
                result[key] = None
            result["detection_rate"] = result["recall"]
            result["interpretation"] = "malicious-only challenge; no negatives available to estimate false-positive performance"
        return result
