# ИДЗ СИИ — синтез русской речи из текста

Пашенцев А. А., ПИ-23-1. Программа озвучивает русский текст локально
и сохраняет результат в WAV. В меню можно выбрать женский голос Ирина,
стилизацию детского голоса или классический режим eSpeak NG.

## Женский и детский голоса

Для установки на новом компьютере понадобятся Python 3.12 и подключение
к Интернету. Откройте терминал в папке `ИДЗ`, создайте виртуальное
окружение и установите зависимости.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models
curl -fL -o models/ru_RU-irina-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/7e394cb/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx
curl -fL -o models/ru_RU-irina-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/7e394cb/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json
```

Для Windows используйте `py -3.12 -m venv .venv` и путь
`.venv\Scripts\python.exe`. Оба файла модели можно скачать со
[страницы голоса Ирина](https://huggingface.co/rhasspy/piper-voices/tree/7e394cb/ru/ru_RU/irina/medium)
в папку `models`. После установки генерация работает без сети.

```bash
.venv/bin/python synth.py
.venv/bin/python synth.py --voice female --text "Привет! Это женский голос Ирина." -o мой_текст.wav
.venv/bin/python synth.py --voice female --file пример.txt -o женский.wav
.venv/bin/python synth.py --voice child --file пример.txt -o детский.wav
```

В меню **1** выбирает Ирину, **2** — детский вариант, **3** — eSpeak NG.
После выбора введите фразу. Результат сохранится как `speech.wav`.
В детском режиме Praat повышает основной тон и частоты формант голоса
Ирина, сохраняя длительность фразы. Сравнить звучание можно по файлам
[`07_женский.wav`](примеры/07_женский.wav) и
[`08_детский.wav`](примеры/08_детский.wav). Они озвучивают один текст.

`--speed` задаёт относительный темп в Piper: 160 — обычный, меньше —
медленнее, больше — быстрее. Для параметров `--pitch` и `--ipa`
используется классический режим.

## Классический режим eSpeak NG

Нужны Python 3.10+ и eSpeak NG. На Mac с Homebrew:

```bash
brew install espeak-ng
espeak-ng --version
```

В Debian и Ubuntu: `sudo apt install espeak-ng`. Для Windows можно скачать
установщик из [официальных выпусков](https://github.com/espeak-ng/espeak-ng/releases)
и добавить папку с `espeak-ng.exe` в PATH.

Выполняй команды из папки проекта. Сторонние модули Python не нужны.

```bash
python3 synth.py --voice classic
python3 synth.py --text "ИДЗ по ИИ выполняется в ЛГТУ." --ipa -o demo.wav
python3 synth.py --file "пример.txt" --speed 100 --pitch 50 -o slow.wav
python3 synth.py --file "пример.txt" --speed 220 --pitch 50 -o fast.wav
python3 experiment.py
```

Первая команда предложит ввести одну строку и сохранит её как `speech.wav`.
Команды с параметрами без `--voice` запускают eSpeak NG.
Вторая покажет подготовленную фразу и фонемы. Следующие две сохранят один текст
с разным темпом. На Mac можно прослушать файлы командой `afplay slow.wav`
или открыть их обычным проигрывателем. Программа принимает темп от 80 до 300
и высоту от 0 до 99. По умолчанию используются 160 и 50.

`experiment.py` повторяет синтез всех шести примеров и обновляет записи
`01.wav`–`06.wav` и таблицу `результаты.csv` в папке `примеры`.
В таблице приведены длительность WAV и медиана семи полных вызовов синтеза.
Длительность записи и время обработки измеряются отдельно.

## Для защиты

1. Запусти `.venv/bin/python synth.py`, выбери голос 1 и введи фразу.
   Прослушай `speech.wav` и повтори запуск с той же фразой и голосом 2.
2. Покажи, что текст с сокращениями превращается в «и дэ зэ по и и
   выполняется в эл гэ тэ у». Для этого подойдёт запись `примеры/06.wav`.
3. Включи записи `01.wav` и `03.wav`: фраза одинаковая, а темп 100 и 220
   даёт примерно 3,94 и 2,09 секунды соответственно.
4. Для проверки ошибки передай `--text "   "`. Программа завершится с
   понятным сообщением, а выходной файл не появится.
