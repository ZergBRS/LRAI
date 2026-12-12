"""Обучение сети для пауз и проверка на отложенных примерах."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from pauses import DURATIONS_MS, WEIGHTS, features, probabilities

HERE = Path(__file__).resolve().parent
SEED = 23
EPOCHS = 600
HIDDEN = 12
LEARNING_RATE = 0.1
REGULARIZATION = 0.002


def read_examples():
    with (HERE / "pause_examples.tsv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    inputs = np.asarray([
        features(row["left"], row["right"], row["new_line"] == "1") for row in rows
    ])
    targets = np.asarray([DURATIONS_MS.index(int(row["pause_ms"])) for row in rows])
    train_mask = np.asarray([row["split"] == "train" for row in rows])
    test_mask = np.asarray([row["split"] == "test" for row in rows])
    if not (train_mask | test_mask).all() or not (train_mask.any() and test_mask.any()):
        raise ValueError("Разметка должна содержать обучающую и отложенную выборки.")
    return inputs[train_mask], targets[train_mask], inputs[test_mask], targets[test_mask]


def train(inputs, targets):
    rng = np.random.default_rng(SEED)
    class_count = len(DURATIONS_MS)
    w1 = rng.normal(0, 0.2, (inputs.shape[1], HIDDEN))
    b1 = np.zeros(HIDDEN)
    w2 = rng.normal(0, 0.2, (HIDDEN, class_count))
    b2 = np.zeros(class_count)
    labels = np.eye(class_count)[targets]
    weights = (w1, b1, w2, b2)
    for epoch in range(EPOCHS):
        hidden = np.tanh(inputs @ w1 + b1)
        prediction = probabilities(inputs, weights)
        if epoch in (0, 99, 299, EPOCHS - 1):
            loss = -np.log(prediction[np.arange(len(targets)), targets]).mean()
            print(f"Эпоха {epoch + 1:3d} · ошибка обучения {loss:.4f}")
        delta = (prediction - labels) / len(targets)
        hidden_delta = (delta @ w2.T) * (1 - hidden**2)
        w2 -= LEARNING_RATE * (hidden.T @ delta + REGULARIZATION * w2)
        b2 -= LEARNING_RATE * delta.sum(axis=0)
        w1 -= LEARNING_RATE * (inputs.T @ hidden_delta + REGULARIZATION * w1)
        b1 -= LEARNING_RATE * hidden_delta.sum(axis=0)
    return weights


def main():
    train_x, train_y, test_x, test_y = read_examples()
    weights = train(train_x, train_y)
    predicted = probabilities(test_x, weights).argmax(axis=1)
    durations = np.asarray(DURATIONS_MS)
    correct = int(np.sum(predicted == test_y))
    mean_error = float(np.abs(durations[predicted] - durations[test_y]).mean())
    baseline = float(np.abs(300 - durations[test_y]).mean())
    matrix = np.zeros((len(durations), len(durations)), dtype=int)
    np.add.at(matrix, (test_y, predicted), 1)
    metrics = {
        "train_examples": len(train_y),
        "test_examples": len(test_y),
        "correct_test": correct,
        "accuracy": correct / len(test_y),
        "mean_error_ms": mean_error,
        "fixed_300_ms_mean_error": baseline,
        "confusion_matrix": matrix.tolist(),
        "epochs": EPOCHS,
        "seed": SEED,
    }
    parameters = dict(zip(("w1", "b1", "w2", "b2"), (array.round(8).tolist() for array in weights)))
    with tempfile.TemporaryDirectory(dir=HERE) as directory:
        weights_file = Path(directory) / WEIGHTS.name
        metrics_file = Path(directory) / "pause_metrics.json"
        weights_file.write_text(json.dumps(parameters, separators=(",", ":")) + "\n", encoding="utf-8")
        metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        weights_file.replace(WEIGHTS)
        metrics_file.replace(HERE / metrics_file.name)
    print(f"Тест: {correct}/{len(test_y)} · средняя ошибка {mean_error:.1f} мс")
    print(f"Постоянная пауза 300 мс: средняя ошибка {baseline:.1f} мс")
    print(f"Веса: {WEIGHTS.name}")


if __name__ == "__main__":
    main()
