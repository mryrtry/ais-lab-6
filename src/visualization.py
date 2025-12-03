"""Графическая аналитика датасета."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class StatsVisualizer:
    """Строит простые графики распределений и корреляций."""

    def __init__(self, output_dir: Path) -> None:
        """
        Parameters
        ----------
        output_dir:
            Каталог, куда будут сохраняться изображения.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_describe(self, df: pd.DataFrame, filename: str = "describe.csv") -> Path:
        """Сохраняет таблицу базовой статистики."""
        describe_path = self.output_dir / filename
        df.describe().to_csv(describe_path)
        return describe_path

    def plot_histograms(
        self,
        df: pd.DataFrame,
        exclude: Iterable[str] | None = None,
        bins: int = 20,
        tag: str | None = None,
    ) -> None:
        """Строит гистограммы по каждому признаку.

        tag позволяет различать исходные и обработанные данные в названиях файлов.
        """
        exclude_set = set(exclude or [])
        prefix = f"{tag}_" if tag else ""
        for column in df.columns:
            if column in exclude_set:
                continue
            plt.figure(figsize=(6, 4))
            plt.hist(df[column], bins=bins, color="#5e81ac", edgecolor="white")
            plt.title(f"Распределение {column}")
            plt.xlabel(column)
            plt.ylabel("Частота")
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{prefix}hist_{column}.png", dpi=150)
            plt.close()

    def plot_boxplots(
        self,
        df: pd.DataFrame,
        exclude: Iterable[str] | None = None,
        tag: str | None = None,
    ) -> None:
        """Строит боксплоты для признаков."""
        exclude_set = set(exclude or [])
        prefix = f"{tag}_" if tag else ""
        for column in df.columns:
            if column in exclude_set:
                continue
            plt.figure(figsize=(4, 6))
            plt.boxplot(df[column], vert=True, patch_artist=True, boxprops=dict(facecolor="#a3be8c"))
            plt.title(f"Боксплот {column}")
            plt.ylabel(column)
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{prefix}box_{column}.png", dpi=150)
            plt.close()

    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        filename: str = "correlation.png",
        tag: str | None = None,
    ) -> Path:
        """Сохраняет тепловую карту корреляций Пирсона."""
        corr = df.corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Корреляция")
        plt.xticks(ticks=np.arange(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
        plt.yticks(ticks=np.arange(len(corr.index)), labels=corr.index)
        plt.title("Корреляции признаков")
        plt.tight_layout()
        prefix = f"{tag}_" if tag else ""
        output_path = self.output_dir / f"{prefix}{filename}"
        plt.savefig(output_path, dpi=150)
        plt.close()
        return output_path
