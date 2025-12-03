"""Загрузчик данных и вспомогательные функции разбиения.

Модуль отделяет работу с внешними файлами от остального кода,
чтобы основной пайплайн оставался компактным.
"""
from pathlib import Path
from typing import Tuple

import pandas as pd


class DataLoader:
    """Отвечает за чтение исходного CSV и подготовку датафрейма."""

    def __init__(self, path: Path) -> None:
        """
        Parameters
        ----------
        path:
            Путь к файлу с данными.
        """
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        """Читает CSV в pandas.DataFrame.

        Raises
        ------
        FileNotFoundError:
            Если файл не существует.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Файл {self.path} не найден")
        return pd.read_csv(self.path)


def train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int | None = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Делит датафрейм на обучающую и тестовую части.

    Параметры разделения вынесены сюда, чтобы не тянуть внешние библиотеки.

    Parameters
    ----------
    df:
        Полный набор данных.
    test_size:
        Доля тестовой выборки (0 < test_size < 1).
    random_state:
        Фиксация генератора для воспроизводимости.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть в диапазоне (0, 1)")

    df_shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    split_idx = int(len(df_shuffled) * (1 - test_size))
    train_df = df_shuffled.iloc[:split_idx].copy()
    test_df = df_shuffled.iloc[split_idx:].copy()
    return train_df, test_df
