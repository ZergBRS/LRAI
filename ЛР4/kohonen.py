"""ЛР4. Конкурентное обучение Кохонена на двумерных точках."""
import argparse
import csv
import json
import math
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter

HERE = Path(__file__).resolve().parent


def load_points(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["x1", "x2"]:
            raise ValueError("Заголовок CSV должен быть x1,x2")
        points = [(float(row["x1"]), float(row["x2"])) for row in reader]
    if not points or any(not math.isfinite(v) for point in points for v in point):
        raise ValueError("Нужны конечные координаты")
    return points


def distance2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def prepare(points, neurons, epochs, seed):
    rng = random.Random(seed)
    initial = []
    while len(initial) < neurons:
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        length = math.hypot(x, y)
        if length > 0:
            initial.append((x / length, y / length))
    orders = [rng.sample(range(len(points)), len(points)) for _ in range(epochs)]
    return initial, orders


def train(points, initial, orders, rate, fatigue=0.0):
    """У каждого образца один победитель, меняются только его веса."""
    weights = initial.copy()
    count = len(weights)
    tiredness = [0.0] * count
    wins = [0] * count
    fatigue_changes = 0
    for epoch, order in enumerate(orders):
        progress = epoch / max(1, len(orders) - 1)
        alpha = rate * (0.02 / rate) ** progress
        penalty = fatigue * (1 - progress)
        for index in order:
            point = points[index]
            distances = [distance2(point, w) for w in weights]
            nearest = distances.index(min(distances))
            winner = nearest
            if penalty > 0:
                scores = [d + penalty * f for d, f in zip(distances, tiredness)]
                winner = scores.index(min(scores))
                fatigue_changes += winner != nearest
                # У всех нейронов усталость затухает, у победителя растёт.
                tiredness = [0.8 * f for f in tiredness]
                tiredness[winner] += 0.2
            x, y = weights[winner]
            weights[winner] = (x + alpha * (point[0] - x), y + alpha * (point[1] - y))
            wins[winner] += 1
    return weights, wins, fatigue_changes


def evaluate(raw, points, weights, scale):
    labels = [min(range(len(weights)), key=lambda j: distance2(x, weights[j])) for x in points]
    clusters = []
    for j, w in enumerate(weights):
        members = [x for x, label in zip(raw, labels) if label == j]
        center = tuple(sum(col) / len(col) for col in zip(*members)) if members else None
        # Обратное преобразование восстанавливает размерность исходных данных.
        unscaled = (scale * w[0], scale * w[1])
        # Проекция центра на луч весов минимизирует расстояние до центра.
        norm2 = distance2(w, (0, 0))
        factor = max(0.0, sum(a * b for a, b in zip(center, w)) / norm2) if center and norm2 else None
        scaled = (factor * w[0], factor * w[1]) if factor is not None else None
        clusters.append({"size": len(members), "weight": w, "center": center,
                         "unscaled": unscaled, "factor": factor, "scaled": scaled})
    mse = sum(distance2(x, weights[j]) for x, j in zip(points, labels)) / len(points)
    return {"labels": labels, "clusters": clusters, "mse": mse}


def experiment(raw, neurons, epochs, seed, rate, repeats):
    scale = max(math.hypot(*point) for point in raw)
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Максимальная длина исходного вектора должна быть конечной и положительной")
    points = [(x / scale, y / scale) for x, y in raw]
    initial, orders = prepare(points, neurons, epochs, seed)
    modes = {"wta": 0.0, "fatigue": 0.8}
    durations = {name: [] for name in modes}
    results = {}
    for repeat in range(repeats):
        # Чередуем порядок, чтобы снизить влияние того, кто выполняется первым.
        order = list(modes) if repeat % 2 == 0 else list(reversed(modes))
        for name in order:
            start = perf_counter()
            weights, wins, changes = train(points, initial, orders, rate, modes[name])
            durations[name].append((perf_counter() - start) * 1000)
            if repeat == 0:
                results[name] = evaluate(raw, points, weights, scale)
                results[name].update(wins=wins, fatigue_changes=changes)
    for name, result in results.items():
        result["median_ms"] = median(durations[name])
        result["times_ms"] = durations[name]
    return {"raw": raw, "normalized": points, "scale": scale, "initial": initial,
            "epochs": epochs, "rate": rate, "neurons": neurons, "seed": seed,
            "repeats": repeats, "results": results, "platform": platform.platform(),
            "python": platform.python_version()}


def draw(result, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = plt.get_cmap("tab10").colors

    def axes_style(ax, norm=False):
        ax.axhline(0, color="#777", linewidth=0.6, zorder=0)
        ax.axvline(0, color="#777", linewidth=0.6, zorder=0)
        ax.grid(alpha=0.22)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set(xlabel="x₁ / R" if norm else "x₁", ylabel="x₂ / R" if norm else "x₂")

    def save(fig, name):
        fig.savefig(folder / name, dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.1), layout="constrained")
    raw = result["raw"]
    ax.scatter(*zip(*raw), color="#1d62a5", s=38)
    for point in dict.fromkeys(raw):
        count = raw.count(point)
        if count > 1:
            ax.annotate(f"×{count}", point, xytext=(8, 4), textcoords="offset points")
    axes_style(ax)
    save(fig, "01_исходные_точки.png")

    for normalized, name in [(True, "02_нормированные_веса.png"),
                             (False, "03_масштабированные_веса.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.20, top=0.88, wspace=0.17)
        points = result["normalized"] if normalized else raw
        for ax, (method, model) in zip(axes, result["results"].items()):
            for j, cluster in enumerate(model["clusters"]):
                color = colors[j % len(colors)]
                members = [p for p, label in zip(points, model["labels"]) if label == j]
                if members:
                    ax.scatter(*zip(*members), color=color, s=30, zorder=3)
                end = cluster["weight"] if normalized else cluster["scaled"]
                if end is not None:
                    ax.plot([0, end[0]], [0, end[1]], color=color, linewidth=1.0, zorder=2)
                    ax.annotate("", xy=end, xytext=(0, 0),
                                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6,
                                            "shrinkA": 0, "shrinkB": 0}, zorder=4)
                if not normalized and cluster["center"] is not None:
                    ax.scatter(*cluster["center"], marker="x", c=[color], s=78, zorder=5)
            axes_style(ax, normalized)
            if normalized:
                ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12))
            ax.set_title("Обычный WTA" if method == "wta" else "WTA с утомляемостью")
        handles = [Line2D([], [], color=c, marker="o", linestyle="None", label=f"Нейрон {j+1}")
                   for j, c in enumerate(colors[:min(result["neurons"], len(colors))])]
        if not normalized:
            handles.append(Line2D([], [], color="#444", marker="x", linestyle="None",
                                  label="Центр группы"))
        fig.legend(handles=handles, loc="lower center", ncols=min(5, len(handles)),
                   fontsize=9, frameon=False)
        save(fig, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "вариант_11.csv")
    parser.add_argument("--out", type=Path, default=HERE / "результаты")
    parser.add_argument("--neurons", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--rate", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    try:
        raw = load_points(args.data)
        if not 1 <= args.neurons <= min(10, len(raw)):
            raise ValueError("Число нейронов должно быть от 1 до 10 и не больше числа точек")
        if args.epochs < 2 or args.repeats < 1 or not 0.3 <= args.rate <= 0.7:
            raise ValueError("Нужны ≥2 эпох, ≥1 повтора, скорость от 0.3 до 0.7")
        result = experiment(raw, args.neurons, args.epochs, args.seed, args.rate, args.repeats)
        args.out.mkdir(parents=True, exist_ok=True)
        draw(result, args.out)
        (args.out / "сводка.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    except (OSError, ValueError, TypeError, ImportError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Объектов: {len(raw)}, нейронов: {args.neurons}, эпох: {args.epochs}")
    for name, item in result["results"].items():
        sizes = ", ".join(str(c["size"]) for c in item["clusters"])
        print(f"{name}: размеры групп [{sizes}], MSE={item['mse']:.6f}, "
              f"медиана {item['median_ms']:.3f} мс, смена победителя: {item['fatigue_changes']}")
    print(f"Графики и сводка: {args.out.resolve()}")


if __name__ == "__main__":
    main()
