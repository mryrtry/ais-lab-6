"""Логистическая регрессия, реализованная без сторонних ML-библиотек."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class TrainingHistory:
    """Простой контейнер для хранения кривой потерь."""

    losses: List[float] = field(default_factory=list)

    def add(self, value: float) -> None:
        """Добавляет очередное значение функции потерь."""
        self.losses.append(float(value))


class LogisticRegressionCustom:
    """Классификатор для бинарной задачи с функцией потерь log loss."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        iterations: int = 1000,
        method: str = "gd",
        with_intercept: bool = True,
        tolerance: float = 1e-6,
    ) -> None:
        """
        Parameters
        ----------
        learning_rate:
            Шаг градиентного спуска.
        iterations:
            Максимальное число итераций оптимизации.
        method:
            Алгоритм оптимизации: ``"gd"`` (градиентный спуск) или ``"newton"``.
        with_intercept:
            Добавлять ли свободный член.
        tolerance:
            Порог для остановки по норме градиента.
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.method = method.lower()
        self.with_intercept = with_intercept
        self.tolerance = tolerance
        self.weights_: np.ndarray | None = None
        self.history = TrainingHistory()

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Сигмоида с защитой от переполнения."""
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _log_loss(preds: np.ndarray, y: np.ndarray) -> float:
        """Значение функции потерь log loss."""
        eps = 1e-12
        preds_safe = np.clip(preds, eps, 1 - eps)
        loss = -np.mean(y * np.log(preds_safe) + (1 - y) * np.log(1 - preds_safe))
        return float(loss)

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        """Добавляет столбец единиц для свободного члена."""
        if not self.with_intercept:
            return X
        ones = np.ones((X.shape[0], 1))
        return np.hstack([ones, X])

    def _gradient(self, X: np.ndarray, y: np.ndarray, preds: np.ndarray) -> np.ndarray:
        """Вычисляет градиент функции потерь."""
        return (X.T @ (preds - y)) / X.shape[0]

    def _newton_step(self, X: np.ndarray, gradient: np.ndarray, preds: np.ndarray) -> np.ndarray:
        """Вычисляет шаг оптимизации методом Ньютона с псевдообратной матрицей Гессе."""
        prob_diag = preds * (1 - preds)
        hessian = (X.T * prob_diag) @ X / X.shape[0]
        hessian_inv = np.linalg.pinv(hessian)
        return hessian_inv @ gradient

    def fit(self, X: np.ndarray, y: np.ndarray) -> TrainingHistory:
        """Обучает модель.

        Parameters
        ----------
        X:
            Матрица признаков (n_samples, n_features).
        y:
            Вектор целевой переменной (n_samples,).
        """
        X_aug = self._add_intercept(X)
        self.weights_ = np.zeros(X_aug.shape[1], dtype=float)
        self.history = TrainingHistory()

        for _ in range(self.iterations):
            logits = X_aug @ self.weights_
            preds = self._sigmoid(logits)
            gradient = self._gradient(X_aug, y, preds)

            if self.method == "newton":
                step = self._newton_step(X_aug, gradient, preds)
                self.weights_ -= self.learning_rate * step
            elif self.method == "gd":
                self.weights_ -= self.learning_rate * gradient
            else:
                raise ValueError("method должен быть 'gd' или 'newton'")

            self.history.add(self._log_loss(preds, y))

            if np.linalg.norm(gradient) < self.tolerance:
                break

        return self.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности положительного класса."""
        if self.weights_ is None:
            raise RuntimeError("Сначала вызовите fit.")
        X_aug = self._add_intercept(X)
        logits = X_aug @ self.weights_
        return self._sigmoid(logits)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Бинарные предсказания по заданному порогу."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
