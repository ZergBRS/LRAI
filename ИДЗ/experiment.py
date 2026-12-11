"""Апробация синтеза на контрольном наборе."""
import csv
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

from synth import synthesize

HERE = Path(__file__).resolve().parent
SAMPLES = [
    ("01", "Сегодня мы проверяем локальный синтез речи.", 100),
    ("02", "Сегодня мы проверяем локальный синтез речи.", 160),
    ("03", "Сегодня мы проверяем локальный синтез речи.", 220),
    ("04", "Вы готовы? Тогда начинаем!", 160),
    ("05", "В группе 23 студента. Занятие начнётся в 9 часов.", 160),
    ("06", "ИДЗ по ИИ выполняется в ЛГТУ.", 160),
]


def main():
    output = HERE / "примеры"
    output.mkdir(exist_ok=True)
    rows = []
    for case, text, speed in SAMPLES:
        times = []
        path = output / f"{case}.wav"
        for _ in range(7):
            start = perf_counter()
            prepared, info = synthesize(text, path, speed)
            times.append((perf_counter() - start) * 1000)
        rows.append({"id": case, "text": text, "prepared": prepared,
                     "speed": speed, "pitch": 50, **info,
                     "median_ms": round(median(times), 3)})
        print(f"{case}: {info['seconds']:.3f} с, {info['hz']} Гц")
    with (output / "результаты.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    durations = [row["seconds"] for row in rows[:3]]
    assert durations[0] > durations[1] > durations[2], durations
    engine = subprocess.check_output(["espeak-ng", "--version"], text=True)
    print(engine.split("Data at:")[0].strip())


if __name__ == "__main__":
    main()
