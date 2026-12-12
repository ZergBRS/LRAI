"""Локальный нейросетевой синтез и стилизация детского голоса."""

import wave
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "models" / "ru_RU-irina-medium.onnx"


def synthesize_voice(text, output, speed, child=False, neural_pauses=False, pause_scale=1):
    config = MODEL.with_suffix(".onnx.json")
    if not MODEL.is_file() or not config.is_file():
        raise RuntimeError("Поместите модель Ирина и её конфигурацию в models (см. README.md).")
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError as error:
        raise RuntimeError("Установите пакеты из requirements.txt.") from error

    voice = PiperVoice.load(MODEL, config_path=config)
    options = SynthesisConfig(length_scale=160 / speed, volume=0.86)
    parts, pauses_ms = [text], []
    if neural_pauses:
        from pauses import plan_pauses
        parts, pauses_ms = plan_pauses(text)
        pauses_ms = [duration * pause_scale for duration in pauses_ms]
    with wave.open(str(output), "wb") as wav:
        if pauses_ms:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            sample_rate = voice.config.sample_rate
            wav.setframerate(sample_rate)
            for index, part in enumerate(parts):
                if index:
                    frames = round(sample_rate * pauses_ms[index - 1] / 1000)
                    wav.writeframesraw(b"\0\0" * frames)
                for chunk in voice.synthesize(part, syn_config=options):
                    wav.writeframesraw(chunk.audio_int16_bytes)
        else:
            voice.synthesize_wav(text, wav, syn_config=options)
    if child:
        stylize_child(output)
    return pauses_ms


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
