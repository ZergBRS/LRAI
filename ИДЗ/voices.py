"""Локальный нейросетевой синтез и стилизация детского голоса."""

import wave
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "models" / "ru_RU-irina-medium.onnx"


def synthesize_voice(text, output, speed, child=False):
    config = MODEL.with_suffix(".onnx.json")
    if not MODEL.is_file() or not config.is_file():
        raise RuntimeError("Поместите модель Ирина и её конфигурацию в models (см. README.md).")
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError as error:
        raise RuntimeError("Установите пакеты из requirements.txt.") from error

    voice = PiperVoice.load(MODEL, config_path=config)
    options = SynthesisConfig(length_scale=160 / speed, volume=0.86)
    with wave.open(str(output), "wb") as wav:
        voice.synthesize_wav(text, wav, syn_config=options)
    if child:
        stylize_child(output)


def stylize_child(path):
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError as error:
        raise RuntimeError("Установите пакеты из requirements.txt.") from error

    sound = parselmouth.Sound(str(path))
    # Высота основного тона и форманты меняются при том же темпе речи.
    shifted = call(sound, "Change speaker", 75, 600, 1.18, 1.38, 1.05, 1.0)
    shifted.scale_peak(0.86)
    shifted.save(str(path), "WAV")
