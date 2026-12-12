"""Прогноз дополнительных пауз между фрагментами текста."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("pause_weights.json")
DURATIONS_MS = (150, 300, 500)
BOUNDARY = re.compile(r'(?:[.!?…]+[»”"’\)\]]*)[ \t]+|\n+')
ABBREVIATION = re.compile(r"\b(?:[А-ЯЁ]|(?i:г|ул|им|см|рис|стр))\.$")
TRANSITIONS = {"итак", "теперь", "наконец", "во-первых", "далее", "однако", "поэтому"}
CONTINUATIONS = {"и", "а", "но", "это", "затем", "потом", "тогда", "он", "она", "они"}


def features(left, right, new_line):
    ending = left.rstrip('»”"’)]')
    first = re.search(r"[а-яё]+(?:-[а-яё]+)*", right.lower())
    word = first.group() if first else ""
    return [
        float(new_line),
        float("?" in ending[-3:]),
        float("!" in ending[-3:]),
        float(ending.endswith(("…", "..."))),
        float(word in TRANSITIONS),
        float(word in CONTINUATIONS),
        min(len(left.split()), 24) / 24,
        min(len(right.split()), 24) / 24,
        float(right.startswith(("—", "–", "«", '"'))),
    ]


def probabilities(inputs, weights):
    w1, b1, w2, b2 = weights
    hidden = np.tanh(inputs @ w1 + b1)
    logits = hidden @ w2 + b2
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


@lru_cache(maxsize=1)
def load_weights():
    parameters = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    return tuple(np.asarray(parameters[key]) for key in ("w1", "b1", "w2", "b2"))


def plan_pauses(text):
    """Возвращает последовательность фрагментов и миллисекунды между ними."""
    parts, new_lines = [], []
    start = 0
    for boundary in BOUNDARY.finditer(text):
        gap = boundary.group()
        new_line = gap.startswith("\n")
        end = boundary.start() if new_line else boundary.start() + len(gap.rstrip())
        left = text[start:end].strip()
        right = text[boundary.end():].lstrip()
        if not any(char.isalnum() for char in left) or not any(char.isalnum() for char in right):
            continue
        if not new_line and (ABBREVIATION.search(left) or right[0] in ".,!?…"):
            continue
        parts.append(left)
        new_lines.append(new_line)
        start = boundary.end()
    parts.append(text[start:].strip())
    if len(parts) == 1:
        return parts, []
    inputs = np.asarray([
        features(left, right, new_line)
        for left, right, new_line in zip(parts, parts[1:], new_lines)
    ])
    classes = probabilities(inputs, load_weights()).argmax(axis=1)
    return parts, [DURATIONS_MS[index] for index in classes]
