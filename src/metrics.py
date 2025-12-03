"""Метрики качества для бинарной классификации без sklearn."""
from __future__ import annotations

from typing import Dict

import numpy as np


def _safe_div(num: float, denom: float) -> float:
    """Возвращает отношение или 0, если знаменатель равен нулю."""
    return num / denom if denom != 0 else 0.0


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Доля правильных ответов."""
    return float(np.mean(y_true == y_pred))


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Точность: TP / (TP + FP)."""
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    return _safe_div(tp, tp + fp)


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Полнота: TP / (TP + FN)."""
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return _safe_div(tp, tp + fn)


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1-мера: гармоническое среднее precision и recall."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return _safe_div(2 * p * r, p + r)


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Возвращает словарь с основными метриками."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
