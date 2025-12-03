"""Инструменты для очистки и стандартизации данных."""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


class DataPreprocessor:
    """Очистка пропусков, стандартизация признаков и выделение целевой переменной."""

    def __init__(
        self,
        target_column: str = "Outcome",
        zero_as_missing: Iterable[str] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        target_column:
            Имя столбца с целевой переменной.
        zero_as_missing:
            Названия признаков, где нули считаются пропусками и должны быть заменены медианой.
        """
        self.target_column = target_column
        self.zero_as_missing = list(
            zero_as_missing
            if zero_as_missing is not None
            else ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        )
        self.medians_: Dict[str, float] = {}
        self.imputation_models_: Dict[str, np.ndarray] = {}
        self.means_: pd.Series | None = None
        self.stds_: pd.Series | None = None
        self.feature_names_: list[str] | None = None

    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        """Сохраняет статистики для дальнейшего преобразования.

        Вычисляются медианы (считаются по ненулевым значениям),
        а также средние и стандартные отклонения для стандартизации признаков.
        """
        self._fit_imputers(df)
        clean_df = self._apply_imputation(df.copy())
        features = clean_df.drop(columns=[self.target_column])
        self.feature_names_ = list(features.columns)

        self.means_ = features.mean()
        self.stds_ = features.std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Применяет сохранённые статистики и возвращает массивы признаков и целевой переменной."""
        if self.feature_names_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("Сначала вызовите fit, чтобы вычислить статистики.")

        clean_df = self._apply_imputation(df.copy())
        features = clean_df[self.feature_names_]
        scaled_features = (features - self.means_) / self.stds_
        target = clean_df[self.target_column].astype(float)
        return scaled_features.to_numpy(dtype=float), target.to_numpy(dtype=float)

    def transform_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Возвращает датафрейм с масштабированными признаками и целевой переменной.

        Удобно для построения графиков уже после очистки и стандартизации.
        """
        if self.feature_names_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("Сначала вызовите fit, чтобы вычислить статистики.")

        clean_df = self._apply_imputation(df.copy())
        features = clean_df[self.feature_names_]
        scaled_features = (features - self.means_) / self.stds_
        processed = scaled_features.copy()
        processed[self.target_column] = clean_df[self.target_column].astype(float).reset_index(drop=True)
        return processed

    def impute_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Возвращает датафрейм после восстановления невозможных нулей (без стандартизации)."""
        if not self.imputation_models_ and not self.medians_:
            raise RuntimeError("Сначала вызовите fit, чтобы сохранить модели импутации.")
        return self._apply_imputation(df.copy())

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Комбинация fit и transform для удобства."""
        self.fit(df)
        return self.transform(df)

    def _fit_imputers(self, df: pd.DataFrame) -> None:
        """Сохраняет медианы и веса линейной регрессии для признаков с невозможными нулями."""
        self.medians_.clear()
        self.imputation_models_.clear()
        for column in self.zero_as_missing:
            if column not in df.columns:
                continue
            non_zero_mask = df[column] != 0
            non_zero_values = df.loc[non_zero_mask, column]
            self.medians_[column] = float(non_zero_values.median()) if len(non_zero_values) else 0.0

            model = self._train_regression_model(df, column, non_zero_mask)
            if model is not None:
                self.imputation_models_[column] = model

    def _train_regression_model(
        self, df: pd.DataFrame, target_column: str, non_zero_mask: pd.Series
    ) -> np.ndarray | None:
        """Обучает простую линейную регрессию для восстановления признака по остальным."""
        feature_cols = [
            col for col in df.columns if col not in (target_column, self.target_column)
        ]
        if not feature_cols or non_zero_mask.sum() < 20:
            return None

        X = df.loc[non_zero_mask, feature_cols].to_numpy(dtype=float)
        y = df.loc[non_zero_mask, target_column].to_numpy(dtype=float)
        if X.size == 0:
            return None

        X_aug = np.hstack([np.ones((X.shape[0], 1)), X])
        try:
            weights, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
        except np.linalg.LinAlgError:
            return None
        return weights

    def _apply_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Возвращает датафрейм с восстановленными невозможными нулями."""
        for column in self.zero_as_missing:
            if column not in df.columns:
                continue
            df[column] = df[column].astype(float)

            zero_mask = df[column] == 0
            if zero_mask.any() and column in self.imputation_models_:
                feature_cols = [
                    col for col in df.columns if col not in (column, self.target_column)
                ]
                X_missing = df.loc[zero_mask, feature_cols].to_numpy(dtype=float)
                X_missing_aug = np.hstack([np.ones((X_missing.shape[0], 1)), X_missing])
                weights = self.imputation_models_[column]
                predicted = X_missing_aug @ weights
                min_non_zero = df.loc[df[column] != 0, column].min()
                safe_min = float(min_non_zero) if pd.notna(min_non_zero) else 0.0
                predicted = np.clip(predicted, a_min=max(1e-6, safe_min), a_max=None)
                df.loc[zero_mask, column] = predicted

            # Оставшиеся нули заменяем на медиану, чтобы не оставлять невозможные значения.
            median = self.medians_.get(column, 0.0)
            df.loc[df[column] == 0, column] = median
        return df
