"""Локальный синтез русской речи с помощью eSpeak NG."""
import argparse
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from pathlib import Path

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


def synthesize(text, output, speed=160, pitch=50):
    if not 80 <= speed <= 300 or not 0 <= pitch <= 99:
        raise ValueError("Темп должен быть 80–300, высота — 0–99.")
    prepared = prepare(text)
    output = Path(output)
    if output.suffix.lower() != ".wav":
        raise ValueError("Выходной файл должен иметь расширение .wav.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "speech.wav"
        run_engine(["-s", str(speed), "-p", str(pitch), "-w", str(draft)],
                   prepared)
        info = wav_info(draft)
        draft.replace(output)
    return prepared, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="текст в кавычках")
    source.add_argument("--file", type=Path, help="текстовый файл UTF-8")
    parser.add_argument("-o", "--output", type=Path, default=Path("speech.wav"))
    parser.add_argument("--speed", type=int, default=160)
    parser.add_argument("--pitch", type=int, default=50)
    parser.add_argument("--ipa", action="store_true", help="показать фонемы")
    args = parser.parse_args()
    try:
        if args.file is not None:
            text = args.file.read_text(encoding="utf-8-sig")
        elif args.text is not None:
            text = args.text
        else:
            text = input("Введите текст для озвучивания: ")
        if args.file and args.output.resolve() == args.file.resolve():
            raise ValueError("Для WAV укажите другой путь.")
        prepared, info = synthesize(text, args.output, args.speed, args.pitch)
        print("Подготовленный текст:", prepared)
        if args.ipa:
            print("Фонемы:", run_engine(["-q", "--ipa"], prepared))
        print(f"WAV: {info['hz']} Гц, {info['bits']} бит, "
              f"каналов: {info['channels']}, {info['seconds']:.3f} с")
        print(args.output.resolve())
    except (OSError, EOFError, ValueError, RuntimeError, wave.Error,
            subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
