"""Запуск полного цикла: загрузка, визуализация, обучение и оценка."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.data_loader import DataLoader, train_test_split
from src.logistic_regression import LogisticRegressionCustom
from src.metrics import evaluate_classification
from src.preprocessing import DataPreprocessor
from src.visualization import StatsVisualizer


@dataclass
class ExperimentConfig:
    """Набор гиперпараметров для одной попытки обучения."""

    method: str
    learning_rate: float
    iterations: int


class ExperimentRunner:
    """Оркестратор для подготовки данных и перебора гиперпараметров."""

    def __init__(
        self,
        data_path: Path,
        output_dir: Path = Path("artifacts"),
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.test_size = test_size
        self.random_state = random_state
        self.visualizer = StatsVisualizer(self.output_dir)

    def _prepare_data(self) -> tuple:
        """Готовит данные: визуализация, сплит, стандартизация."""
        loader = DataLoader(self.data_path)
        df = loader.load()

        # Базовая статистика и графики
        self.visualizer.save_describe(df)
        self.visualizer.plot_histograms(df, exclude=["Outcome"])
        self.visualizer.plot_boxplots(df, exclude=["Outcome"])
        self.visualizer.plot_correlation_heatmap(df.drop(columns=["Outcome"]))

        train_df, test_df = train_test_split(
            df, test_size=self.test_size, random_state=self.random_state
        )

        preprocessor = DataPreprocessor()
        preprocessor.fit(train_df)

        # Визуализация данных после восстановления невозможных нулей (без стандартизации)
        processed_train = preprocessor.impute_dataframe(train_df)
        processed_test = preprocessor.impute_dataframe(test_df)
        processed_full = pd.concat([processed_train, processed_test], ignore_index=True)
        self.visualizer.save_describe(
            processed_full.drop(columns=["Outcome"]), filename="describe_processed.csv"
        )
        self.visualizer.plot_histograms(processed_full, exclude=["Outcome"], tag="processed")
        self.visualizer.plot_boxplots(processed_full, exclude=["Outcome"], tag="processed")
        self.visualizer.plot_correlation_heatmap(
            processed_full.drop(columns=["Outcome"]),
            filename="correlation.png",
            tag="processed",
        )

        X_train, y_train = preprocessor.transform(train_df)
        X_test, y_test = preprocessor.transform(test_df)

        return X_train, X_test, y_train, y_test

    def _run_single(self, cfg: ExperimentConfig, X_train, y_train, X_test, y_test) -> Dict:
        """Обучает одну модель и возвращает метрики."""
        model = LogisticRegressionCustom(
            learning_rate=cfg.learning_rate,
            iterations=cfg.iterations,
            method=cfg.method,
        )
        history = model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = evaluate_classification(y_test, y_pred)
        metrics.update(
            {
                "method": cfg.method,
                "learning_rate": cfg.learning_rate,
                "iterations": cfg.iterations,
                "final_loss": history.losses[-1] if history.losses else None,
            }
        )
        return metrics

    def run(self) -> pd.DataFrame:
        """Запускает набор экспериментов и сохраняет результаты в CSV."""
        X_train, X_test, y_train, y_test = self._prepare_data()

        configs: List[ExperimentConfig] = [
            ExperimentConfig("gd", 0.01, 4000),
            ExperimentConfig("gd", 0.05, 2500),
            ExperimentConfig("gd", 0.1, 1800),
            ExperimentConfig("newton", 1.0, 60),
            ExperimentConfig("newton", 0.5, 80),
        ]

        results: List[Dict] = []
        for cfg in configs:
            metrics = self._run_single(cfg, X_train, y_train, X_test, y_test)
            results.append(metrics)

        results_df = pd.DataFrame(results).sort_values(by="f1", ascending=False)
        csv_path = self.output_dir / "experiment_results.csv"
        results_df.to_csv(csv_path, index=False)
        return results_df
