"""Точка входа для лабораторной работы №6."""
from pathlib import Path

from src.experiment import ExperimentRunner


def main() -> None:
    """Запускает полный цикл обработки и выводит результаты на экран."""
    runner = ExperimentRunner(data_path=Path("data.csv"), output_dir=Path("artifacts"))
    results = runner.run()
    print("Результаты экспериментов (отсортированы по F1):")
    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
        )
    )

    best = results.iloc[0]
    print(
        "\nЛучший набор гиперпараметров:",
        f"метод={best['method']}, lr={best['learning_rate']}, итерации={int(best['iterations'])}",
        f"F1={best['f1']:.4f}",
    )


if __name__ == "__main__":
    main()
