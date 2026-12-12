"""Настольное приложение для локального синтеза русской речи."""

import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QSaveFile, QStandardPaths, QThread, QUrl, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget,
)

from library import Library
from synth import PAUSE_SCALES, VOICES, synthesize

HERE = Path(__file__).resolve().parent
MAX_TEXT = 6000
HORIZONTAL = Qt.Orientation.Horizontal
USER_ROLE = Qt.ItemDataRole.UserRole
PAUSE_LABELS = {0: "Обычное озвучивание", 1: "Паузы сети", 3: "Длинные паузы ×3"}
WAV_NAMES = {0: "речь_обычная.wav", 1: "речь_с_паузами.wav", 3: "речь_с_длинными_паузами.wav"}


def label(text, role=""):
    widget = QLabel(text)
    if role:
        widget.setObjectName(role)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def button(text, role=""):
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def panel():
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(24, 22, 24, 22)
    layout.setSpacing(12)
    return frame, layout


class LoginPage(QWidget):
    authenticated = Signal(object)

    def __init__(self, library):
        super().__init__()
        self.library = library
        self.registering = False
        self.title = label("Вход в профиль", "heading")
        self.username = QLineEdit()
        self.username.setPlaceholderText("Ваш логин")
        self.username.setMaxLength(64)
        self.password = QLineEdit()
        self.password.setPlaceholderText("Ваш пароль")
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setMaxLength(128)
        self.confirm = QLineEdit()
        self.confirm.setPlaceholderText("Повторите пароль")
        self.confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self.confirm.setMaxLength(128)
        self.confirm.hide()
        self.feedback = label("", "error")
        self.feedback.setWordWrap(True)
        self.submit = button("Войти", "primary")
        self.switch = button("Создать профиль", "quiet")
        self.submit.clicked.connect(self.sign_in)
        self.switch.clicked.connect(self.toggle)
        self.username.returnPressed.connect(self.password.setFocus)
        self.password.returnPressed.connect(self.password_entered)
        self.confirm.returnPressed.connect(self.sign_in)

        card, content = panel()
        card.setFixedWidth(410)
        content.setContentsMargins(34, 30, 34, 30)
        for widget in (self.title, label("Логин", "field"), self.username,
                       label("Пароль", "field"), self.password, self.confirm,
                       self.feedback, self.submit, self.switch):
            content.addWidget(widget)
        hint = label("Профили и записи хранятся на этом компьютере.", "muted")
        hint.setWordWrap(True)
        content.addWidget(hint)
        layout = QVBoxLayout(self)
        layout.addStretch()
        layout.addWidget(card, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch()

    def toggle(self):
        self.registering = not self.registering
        self.title.setText("Создание профиля" if self.registering else "Вход в профиль")
        self.submit.setText("Зарегистрироваться" if self.registering else "Войти")
        self.switch.setText("Уже есть профиль" if self.registering else "Создать профиль")
        self.confirm.setVisible(self.registering)
        self.password.setPlaceholderText("От 8 символов" if self.registering else "Ваш пароль")
        self.password.clear()
        self.confirm.clear()
        self.feedback.clear()
        self.username.setFocus()

    def password_entered(self):
        if self.registering:
            self.confirm.setFocus()
        else:
            self.sign_in()

    def sign_in(self):
        username, password = self.username.text(), self.password.text()
        try:
            if self.registering:
                if password != self.confirm.text():
                    raise ValueError("Пароли должны совпадать.")
                profile = self.library.register(username, password)
            else:
                profile = self.library.authenticate(username, password)
                if profile is None:
                    raise ValueError("Неверный логин или пароль.")
        except ValueError as error:
            self.feedback.setText(str(error))
            return
        except sqlite3.Error:
            self.feedback.setText("Не удалось открыть локальную базу профилей.")
            return
        self.password.clear()
        self.confirm.clear()
        self.feedback.clear()
        if self.registering:
            self.toggle()
        self.authenticated.emit(profile)


class SynthesisJob(QThread):
    succeeded = Signal(bytes, float, list)
    failed = Signal(str)

    def __init__(self, text, voice, speed, neural_pauses, pause_scale, parent):
        super().__init__(parent)
        self.text, self.voice, self.speed = text, voice, speed
        self.neural_pauses = neural_pauses
        self.pause_scale = pause_scale

    def run(self):
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "speech.wav"
                _, info = synthesize(
                    self.text, path, self.speed, voice=self.voice,
                    neural_pauses=self.neural_pauses, pause_scale=self.pause_scale,
                )
                self.succeeded.emit(path.read_bytes(), info["seconds"], info.get("pauses_ms", []))
        except Exception as error:
            self.failed.emit(f"Синтез не удался. {error}")


class Studio(QWidget):
    busy_changed = Signal(bool)

    def __init__(self, library, profile):
        super().__init__()
        self.library, self.profile = library, profile
        self.job = None
        self.current_wav = b""
        self.current_pause_scale = 0
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.75)
        self.player.setAudioOutput(self.audio)
        self.buffer = QBuffer(self)

        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("Введите фразу или откройте текстовый файл…")
        self.editor.setMinimumHeight(155)
        self.counter = label("", "muted")
        self.editor.textChanged.connect(self.update_count)
        self.update_count()
        self.voice = QComboBox()
        for key in ("female", "child"):
            self.voice.addItem(VOICES[key], key)
        self.speed = QSlider(HORIZONTAL)
        self.speed.setRange(80, 300)
        self.speed.setValue(160)
        self.speed_label = label("1,00×", "muted")
        self.speed.valueChanged.connect(
            lambda value: self.speed_label.setText(f"{value / 160:.2f}×".replace(".", ","))
        )
        self.neural_pauses = QCheckBox("Нейросетевые паузы между предложениями")
        self.neural_pauses.setChecked(True)
        self.neural_pauses.setToolTip("Этот режим применяется при следующем нажатии «Озвучить».")
        self.pause_scale = QComboBox()
        for name, scale in zip(("Обычные ×1", "Длинные ×3"), PAUSE_SCALES):
            self.pause_scale.addItem(name, scale)
        self.pause_scale.setAccessibleName("Длина нейросетевых пауз")
        self.neural_pauses.toggled.connect(self.pause_scale.setEnabled)
        self.generate = button("Озвучить", "primary")
        self.generate.clicked.connect(self.start_synthesis)
        self.status = label("", "muted")
        self.status.setWordWrap(True)
        self.recording_label = label("", "field")

        self.play = button("Воспроизвести")
        self.play.clicked.connect(self.toggle_playback)
        self.timeline = QSlider(HORIZONTAL)
        self.timeline.setRange(0, 0)
        self.timeline.sliderMoved.connect(self.player.setPosition)
        self.time_label = label("0:00 / 0:00", "muted")
        self.export = button("Сохранить WAV")
        self.export.clicked.connect(self.export_wav)
        self.player.durationChanged.connect(self.refresh_player)
        self.player.positionChanged.connect(self.refresh_player)
        self.player.playbackStateChanged.connect(self.refresh_player)
        self.player.errorOccurred.connect(
            lambda _code, error: self.status.setText(f"Ошибка воспроизведения. {error}")
        )

        self.entries = QListWidget()
        self.entries.setWordWrap(True)
        self.entries.setSpacing(4)
        self.entries.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.entries.currentItemChanged.connect(self.select_recording)
        self.history_hint = label("Здесь появятся озвученные фразы.", "muted")
        self.history_hint.setWordWrap(True)
        self.delete = button("Удалить запись", "quiet")
        self.delete.clicked.connect(self.delete_recording)

        editor_panel = self.make_editor()
        history_panel, history_layout = panel()
        history_panel.setMinimumWidth(310)
        history_layout.addWidget(label("История", "section"))
        history_layout.addWidget(self.history_hint)
        history_layout.addWidget(self.entries, stretch=1)
        history_layout.addWidget(self.delete)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 24)
        layout.setSpacing(16)
        layout.addWidget(editor_panel, stretch=2)
        layout.addWidget(history_panel, stretch=1)
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        shortcut.activated.connect(self.start_synthesis)
        self.refresh_history()

    def make_editor(self):
        frame, layout = panel()
        heading = QHBoxLayout()
        heading.addWidget(label("Озвучивание текста", "section"))
        heading.addStretch()
        open_text = button("Открыть TXT")
        open_text.clicked.connect(self.open_text)
        heading.addWidget(open_text)
        layout.addLayout(heading)
        layout.addWidget(self.editor, stretch=1)
        layout.addWidget(self.counter, alignment=Qt.AlignmentFlag.AlignRight)

        options = QHBoxLayout()
        options.setSpacing(18)
        voice_group, speed_group = QVBoxLayout(), QVBoxLayout()
        voice_group.addWidget(label("Голос", "field"))
        voice_group.addWidget(self.voice)
        speed_group.addWidget(label("Темп", "field"))
        speed_row = QHBoxLayout()
        speed_row.addWidget(self.speed, stretch=1)
        speed_row.addWidget(self.speed_label)
        speed_group.addLayout(speed_row)
        options.addLayout(voice_group, stretch=1)
        options.addLayout(speed_group, stretch=1)
        layout.addLayout(options)
        pauses_row = QHBoxLayout()
        pauses_row.addWidget(self.neural_pauses, stretch=1)
        pauses_row.addWidget(self.pause_scale)
        layout.addLayout(pauses_row)
        layout.addWidget(self.generate)
        layout.addWidget(self.status)
        layout.addWidget(self.recording_label)

        playback = QHBoxLayout()
        playback.addWidget(self.play)
        playback.addWidget(self.timeline, stretch=1)
        playback.addWidget(self.time_label)
        playback.addWidget(self.export)
        layout.addLayout(playback)
        return frame

    def update_count(self):
        count = len(self.editor.toPlainText())
        self.counter.setText(f"{count} / {MAX_TEXT} символов")

    def open_text(self):
        name, _ = QFileDialog.getOpenFileName(self, "Открыть текст", "", "Текст (*.txt)")
        if not name:
            return
        try:
            with Path(name).open(encoding="utf-8-sig") as file:
                text = file.read(MAX_TEXT + 1)
            if len(text) > MAX_TEXT:
                raise ValueError(f"Файл содержит более {MAX_TEXT} символов.")
        except UnicodeError:
            self.status.setText("Сохраните текстовый файл в кодировке UTF-8.")
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
        else:
            self.editor.setPlainText(text)
            self.status.clear()

    def start_synthesis(self):
        if self.job is not None:
            return
        text = self.editor.toPlainText().strip()
        if not any(character.isalnum() for character in text):
            self.status.setText("Введите текст с буквами или цифрами.")
            self.editor.setFocus()
            return
        if len(text) > MAX_TEXT:
            self.status.setText(f"Сократите текст до {MAX_TEXT} символов.")
            return
        self.job = SynthesisJob(
            text, self.voice.currentData(), self.speed.value(), self.neural_pauses.isChecked(),
            self.pause_scale.currentData(), self,
        )
        self.job.succeeded.connect(self.record_ready)
        self.job.failed.connect(self.status.setText)
        self.job.finished.connect(self.synthesis_finished)
        self.generate.setEnabled(False)
        self.entries.setEnabled(False)
        self.player.stop()
        self.refresh_player()
        self.busy_changed.emit(True)
        self.status.setText("Синтез речи…")
        self.job.start()

    def record_ready(self, wav, seconds, pauses_ms):
        notice = f"Запись готова · {seconds:.2f} с".replace(".", ",")
        if pauses_ms:
            preview = ", ".join(map(str, pauses_ms[:5]))
            more = "…" if len(pauses_ms) > 5 else ""
            notice += f" · Добавленные паузы {preview}{more} мс"
        elif self.job.neural_pauses:
            notice += " · Нет границ, куда можно вставить паузу."
        try:
            record_id = self.library.add_recording(
                self.profile.id, self.job.text, self.job.voice, seconds, wav,
                neural_pauses=bool(pauses_ms), pause_scale=self.job.pause_scale,
            )
        except sqlite3.Error:
            self.entries.setCurrentRow(-1)
            self.load_audio(wav, seconds, self.job.pause_scale if pauses_ms else 0)
            self.status.setText(f"{notice}\nИстория недоступна. Запись можно сохранить в WAV.")
        else:
            self.refresh_history(record_id)
            self.status.setText(notice)

    def synthesis_finished(self):
        self.job.deleteLater()
        self.job = None
        self.generate.setEnabled(True)
        self.entries.setEnabled(True)
        self.refresh_player()
        self.busy_changed.emit(False)

    def refresh_history(self, selected_id=None):
        self.entries.blockSignals(True)
        self.entries.clear()
        try:
            entries = self.library.history(self.profile.id)
            for entry in entries:
                snippet = " ".join(entry["text"].split())
                if len(snippet) > 46:
                    snippet = snippet[:45] + "…"
                date = datetime.fromisoformat(entry["created_at"]).replace(tzinfo=timezone.utc)
                tag = "Ирина" if entry["voice"] == "female" else "Детский"
                if entry["neural_pauses"]:
                    tag += f" · {PAUSE_LABELS[entry['pause_scale']]}"
                item = QListWidgetItem(f"{snippet}\n{tag} · {date.astimezone():%d.%m %H:%M}")
                item.setData(USER_ROLE, entry["id"])
                self.entries.addItem(item)
                if entry["id"] == selected_id:
                    self.entries.setCurrentItem(item)
            self.history_hint.setVisible(not entries)
        except sqlite3.Error:
            self.status.setText("Не удалось открыть историю.")
        finally:
            self.entries.blockSignals(False)
        self.select_recording(self.entries.currentItem())

    def select_recording(self, item, _previous=None):
        self.status.clear()
        try:
            record = self.library.recording(self.profile.id, item.data(USER_ROLE)) if item else None
        except sqlite3.Error:
            self.status.setText("Не удалось загрузить запись.")
            record = None
        if record:
            scale = record["pause_scale"] if record["neural_pauses"] else 0
            self.load_audio(record["wav"], record["seconds"], scale)
        else:
            self.load_audio(b"")

    def load_audio(self, wav, seconds=0.0, pause_scale=0):
        self.player.stop()
        self.player.setSource(QUrl())
        self.buffer.close()
        self.current_wav = wav
        self.current_pause_scale = pause_scale
        mode = PAUSE_LABELS[pause_scale]
        duration = f"{seconds:.2f}".replace(".", ",")
        self.recording_label.setText(f"Выбрана запись · {mode} · {duration} с" if wav else "")
        self.recording_label.setVisible(bool(wav))
        self.buffer.setData(wav)
        if wav:
            self.buffer.open(QIODevice.OpenModeFlag.ReadOnly)
            self.player.setSourceDevice(self.buffer, QUrl("memory:recording.wav"))
        self.refresh_player()

    def refresh_player(self, *_):
        available = bool(self.current_wav) and self.job is None
        self.play.setEnabled(available)
        self.export.setEnabled(available)
        self.delete.setEnabled(available and self.entries.currentItem() is not None)
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText("Пауза" if playing else "Воспроизвести")
        duration, position = self.player.duration(), self.player.position()
        self.timeline.setEnabled(available and self.player.isSeekable())
        self.timeline.setMaximum(duration)
        if not self.timeline.isSliderDown():
            self.timeline.setValue(position)
        self.time_label.setText(f"{self.clock(position)} / {self.clock(duration)}")

    @staticmethod
    def clock(milliseconds):
        minutes, seconds = divmod((milliseconds + 500) // 1000, 60)
        return f"{minutes}:{seconds:02d}"

    def toggle_playback(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def export_wav(self):
        wav = self.current_wav
        if not wav or self.job is not None:
            return
        name = WAV_NAMES[self.current_pause_scale]
        dialog = QFileDialog(self, "Сохранить WAV", name, "Аудиозапись (*.wav)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("wav")
        if not dialog.exec():
            return
        path = dialog.selectedFiles()[0]
        if Path(path).suffix.lower() != ".wav":
            self.status.setText("Укажите расширение .wav.")
            return
        output = QSaveFile(path)
        if (output.open(QIODevice.OpenModeFlag.WriteOnly)
                and output.write(wav) == len(wav)
                and output.commit()):
            self.status.setText(f"Сохранено в {Path(path).name}")
        else:
            self.status.setText(f"Не удалось сохранить WAV. {output.errorString()}")

    def delete_recording(self):
        item = self.entries.currentItem()
        if item is None:
            return
        answer = QMessageBox.question(
            self, "Удаление записи", "Удалить выбранную запись из истории?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self.library.delete_recording(self.profile.id, item.data(USER_ROLE))
            except sqlite3.Error:
                self.status.setText("Не удалось удалить запись.")
            else:
                self.refresh_history()
                self.status.setText("Запись удалена из истории.")


class MainWindow(QMainWindow):
    def __init__(self, library):
        super().__init__()
        self.library = library
        self.studio = None
        self.setWindowTitle("Речь")
        self.resize(1060, 710)
        self.setMinimumSize(900, 590)
        self.account = label("", "muted")
        self.logout = button("Выйти")
        self.logout.clicked.connect(self.close_profile)
        self.logout.hide()
        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(28, 12, 24, 12)
        header_layout.setSpacing(18)
        header_layout.addWidget(label("Речь", "brand"))
        header_layout.addWidget(label("Локальный синтез", "muted"))
        header_layout.addStretch()
        header_layout.addWidget(self.account)
        header_layout.addWidget(self.logout)

        self.login = LoginPage(library)
        self.login.authenticated.connect(self.open_profile)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.login)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(self.pages, stretch=1)
        self.setCentralWidget(central)

    def open_profile(self, profile):
        self.studio = Studio(self.library, profile)
        self.studio.busy_changed.connect(self.logout.setDisabled)
        self.pages.addWidget(self.studio)
        self.pages.setCurrentWidget(self.studio)
        self.account.setText(profile.username)
        self.logout.show()
        self.studio.editor.setFocus()

    def close_profile(self):
        self.studio.load_audio(b"")
        self.pages.setCurrentWidget(self.login)
        self.pages.removeWidget(self.studio)
        self.studio.deleteLater()
        self.studio = None
        self.account.clear()
        self.logout.hide()
        self.login.password.setFocus()

    def closeEvent(self, event):
        if self.studio and self.studio.job is not None:
            self.studio.status.setText("Дождитесь завершения синтеза перед закрытием.")
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Речь")
    app.setOrganizationName("SII")
    app.setStyle("Fusion")
    app.setStyleSheet((HERE / "style.qss").read_text(encoding="utf-8"))
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    try:
        library = Library(Path(location) / "library.sqlite3")
    except (OSError, sqlite3.Error) as error:
        QMessageBox.critical(None, "Речь", f"Не удалось открыть локальную базу. {error}")
        return 1
    window = MainWindow(library)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
