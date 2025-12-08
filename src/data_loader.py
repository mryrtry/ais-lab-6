from pathlib import Path
from typing import Tuple

import pandas as pd


class DataLoader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Файл {self.path} не найден")
        return pd.read_csv(self.path)


def train_test_split(
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int | None = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть в диапазоне (0, 1)")
    df_shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    split_idx = int(len(df_shuffled) * (1 - test_size))
    train_df = df_shuffled.iloc[:split_idx].copy()
    test_df = df_shuffled.iloc[split_idx:].copy()
    return train_df, test_df
