"""Прогноза за време за изпълнение чрез линейна регресия."""

import csv
import math
import random
from pathlib import Path
from statistics import linear_regression, mean

DATA_FILE = Path(__file__).with_name("data.csv")
COMPLEXITIES = {
    "1": ("O(n)", lambda n: n),
    "2": ("O(n log n)", lambda n: n * math.log2(n)),
    "3": ("O(n²)", lambda n: n**2),
}


def estimated_operations(size, complexity):
    return COMPLEXITIES[complexity][1](size)


def train_and_evaluate():
    with DATA_FILE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    models = {}
    actual = []
    predicted = []
    for complexity in COMPLEXITIES:
        samples = [
            (estimated_operations(int(row["размер"]), complexity),
             float(row["време_мс"]))
            for row in rows if row["сложност"] == complexity
        ]
        random.Random(13).shuffle(samples)
        test_size = len(samples) // 5
        test, train = samples[:test_size], samples[test_size:]
        operations, times = zip(*train)
        model = linear_regression(operations, times)
        models[complexity] = model
        for operations, elapsed in test:
            actual.append(elapsed)
            predicted.append(max(0.0, model.intercept + model.slope * operations))

    mae = mean(abs(a - p) for a, p in zip(actual, predicted))
    return models, mae, len(actual)


def main():
    models, mae, test_count = train_and_evaluate()
    print("Прогноза за време за изпълнение")
    print(f"Средна абсолютна грешка върху {test_count} тестови примера: {mae:.3f} мс")
    print("Моделът е обучен със синтетични данни.")

    while True:
        try:
            raw = input("\nРазмер на входа от 10 до 1000 (Enter за край): ").strip()
            if not raw:
                break
            try:
                size = int(raw)
            except ValueError:
                print("Въведи цяло число.")
                continue
            if not 10 <= size <= 1000:
                print("Въведи число от 10 до 1000.")
                continue

            for option, (label, _) in COMPLEXITIES.items():
                print(f"{option}. {label}")
            complexity = input("Избери сложност (1, 2 или 3): ").strip()
            if complexity not in COMPLEXITIES:
                print("Невалиден избор. Опитай отново.")
                continue

            model = models[complexity]
            operations = estimated_operations(size, complexity)
            prediction = max(0.0, model.intercept + model.slope * operations)
            print(f"Прогнозно време: {prediction:.3f} мс")
        except (EOFError, KeyboardInterrupt):
            break
    print("Край.")


if __name__ == "__main__":
    main()
