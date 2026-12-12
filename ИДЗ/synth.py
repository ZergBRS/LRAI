"""Локальный синтез русской речи с помощью Piper или eSpeak NG."""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import wave
from pathlib import Path

from voices import synthesize_voice

VOICES = {"female": "Женский (Ирина)", "child": "Детский (стилизация)",
          "classic": "Классический (eSpeak NG)"}
PAUSE_SCALES = (1, 3)
ABBREVIATIONS = {"ЛГТУ": "эл гэ тэ у", "ИДЗ": "и дэ зэ", "ИИ": "и и", "ПК": "пэ ка"}
SHORT_FORMS = {
    r"(?<!\w)т\.[ \t]*д\.(?!\w)": "и так далее",
    r"(?<!\w)т\.[ \t]*е\.(?!\w)": "то есть",
}


def prepare(text):
    """Сохраняет границы фраз и раскрывает сокращения из словаря."""
    text = unicodedata.normalize("NFC", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    if not any(ch.isalnum() for ch in text):
        raise ValueError("Введите текст с буквами или цифрами.")
    if "\0" in text:
        raise ValueError("Текст содержит нулевой символ.")
    for pattern, spoken in SHORT_FORMS.items():
        text = re.sub(pattern, spoken, text)
    for word, spoken in ABBREVIATIONS.items():
        text = re.sub(rf"\b{word}\b", spoken, text)
    return text


def run_engine(arguments, text):
    engine = shutil.which("espeak-ng")
    if not engine:
        raise RuntimeError("Установите eSpeak NG и добавьте espeak-ng в PATH.")
    command = [engine, "-b", "1", "-v", "ru", *arguments, "--stdin"]
    result = subprocess.run(command, input=text, capture_output=True,
                            encoding="utf-8", errors="strict", timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Ошибка eSpeak NG.")
    return result.stdout.strip()


def wav_info(path):
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        if not frames or not any(wav.readframes(frames)):
            raise ValueError("Движок не вернул звуковой сигнал.")
        return {"frames": frames, "hz": rate, "bits": wav.getsampwidth() * 8,
                "channels": wav.getnchannels(), "seconds": frames / rate}


def synthesize(text, output, speed=160, pitch=50, *,
               voice="classic", neural_pauses=False, pause_scale=1):
    if not 80 <= speed <= 300 or not 0 <= pitch <= 99:
        raise ValueError("Темп должен быть 80–300, высота — 0–99.")
    if voice not in VOICES:
        raise ValueError("Неизвестный голос.")
    if pause_scale not in PAUSE_SCALES:
        raise ValueError("Длина пауз задаётся множителем 1 или 3.")
    if voice == "classic" and neural_pauses:
        raise ValueError("Нейросетевые паузы доступны для голосов female и child.")
    if voice != "classic" and pitch != 50:
        raise ValueError("Параметр --pitch доступен для голоса classic.")
    prepared = prepare(text)
    output = Path(output)
    if output.suffix.lower() != ".wav":
        raise ValueError("Выходной файл должен иметь расширение .wav.")
    output.parent.mkdir(parents=True, exist_ok=True)
    pauses_ms = []
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "speech.wav"
        if voice == "classic":
            run_engine(["-s", str(speed), "-p", str(pitch), "-w", str(draft)],
                       prepared)
        else:
            pauses_ms = synthesize_voice(
                prepared, draft, speed, child=voice == "child",
                neural_pauses=neural_pauses, pause_scale=pause_scale,
            )
        info = wav_info(draft)
        draft.replace(output)
    if neural_pauses:
        info["pauses_ms"] = pauses_ms
    return prepared, info


def select_voice():
    choices = dict(zip(("1", "2", "3"), VOICES))
    for key, voice in choices.items():
        print(f"{key} — {VOICES[voice]}")
    choice = input("Голос [1]: ").strip() or "1"
    if choice not in choices:
        raise ValueError("Выберите голос 1, 2 или 3.")
    return choices[choice]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="текст в кавычках")
    source.add_argument("--file", type=Path, help="текстовый файл UTF-8")
    parser.add_argument("-o", "--output", type=Path, default=Path("speech.wav"))
    parser.add_argument("--speed", type=int, default=160)
    parser.add_argument("--pitch", type=int, default=50)
    parser.add_argument("--voice", choices=VOICES, help="режим озвучивания")
    parser.add_argument("--neural-pauses", action="store_true", help="паузы обученной модели")
    parser.add_argument("--pause-scale", type=int, choices=PAUSE_SCALES, default=1,
                        help="множитель длительности нейросетевых пауз")
    parser.add_argument("--ipa", action="store_true", help="показать фонемы")
    args = parser.parse_args()
    try:
        voice = args.voice
        if voice is None and len(sys.argv) == 1 and sys.stdin.isatty():
            voice = select_voice()
        voice = voice or "classic"
        if args.ipa and voice != "classic":
            raise ValueError("Параметр --ipa доступен для голоса classic.")
        if args.file is not None:
            text = args.file.read_text(encoding="utf-8-sig")
        elif args.text is not None:
            text = args.text
        else:
            text = input("Введите текст для озвучивания: ")
        if args.file and args.output.resolve() == args.file.resolve():
            raise ValueError("Для WAV укажите другой путь.")
        prepared, info = synthesize(
            text, args.output, args.speed, args.pitch, voice=voice,
            neural_pauses=args.neural_pauses, pause_scale=args.pause_scale,
        )
        print("Голос:", VOICES[voice])
        print("Подготовленный текст:", prepared)
        if args.ipa:
            print("Фонемы:", run_engine(["-q", "--ipa"], prepared))
        if info.get("pauses_ms"):
            print("Добавленные паузы, мс:", ", ".join(map(str, info["pauses_ms"])))
        print(f"WAV: {info['hz']} Гц, {info['bits']} бит, "
              f"каналов: {info['channels']}, {info['seconds']:.3f} с")
        print(args.output.resolve())
    except (OSError, EOFError, ValueError, RuntimeError, wave.Error,
            subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
