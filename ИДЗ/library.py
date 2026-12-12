"""Локальные профили и история синтеза."""

import hashlib
import hmac
import re
import secrets
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    id: int
    username: str


def password_hash(password, salt):
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1,
        maxmem=192 * 1024**2, dklen=32,
    )


def normalize_username(username):
    return unicodedata.normalize("NFKC", username.strip())


class Library:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL,
                    username_key TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recordings (
                    id INTEGER PRIMARY KEY,
                    profile_id INTEGER NOT NULL REFERENCES profiles(id),
                    text TEXT NOT NULL,
                    voice TEXT NOT NULL,
                    seconds REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    wav BLOB NOT NULL,
                    neural_pauses INTEGER NOT NULL DEFAULT 0,
                    pause_scale INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS recordings_by_profile
                    ON recordings(profile_id, id DESC);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {column["name"] for column in db.execute("PRAGMA table_info(recordings)")}
            if "neural_pauses" not in columns:
                db.execute("ALTER TABLE recordings ADD COLUMN neural_pauses INTEGER NOT NULL DEFAULT 0")
            if "pause_scale" not in columns:
                db.execute("ALTER TABLE recordings ADD COLUMN pause_scale INTEGER NOT NULL DEFAULT 1")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def register(self, username, password):
        username = normalize_username(username)
        if not re.fullmatch(r"[\w.-]{3,32}", username):
            raise ValueError("Логин: от 3 до 32 букв, цифр или знаков . _ -")
        if not 8 <= len(password) <= 128:
            raise ValueError("Пароль должен содержать от 8 до 128 символов.")
        salt = secrets.token_bytes(16)
        verifier = password_hash(password, salt)
        try:
            with self.connect() as db:
                cursor = db.execute(
                    """INSERT INTO profiles (username, username_key, salt, password_hash)
                       VALUES (?, ?, ?, ?)""",
                    (username, username.casefold(), salt, verifier),
                )
                return Profile(cursor.lastrowid, username)
        except sqlite3.IntegrityError as error:
            raise ValueError("Этот логин уже занят.") from error

    def authenticate(self, username, password):
        username = normalize_username(username)
        if not username or not 8 <= len(password) <= 128:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT id, username, salt, password_hash FROM profiles WHERE username_key = ?",
                (username.casefold(),),
            ).fetchone()
        if row and hmac.compare_digest(password_hash(password, row["salt"]), row["password_hash"]):
            return Profile(row["id"], row["username"])
        return None

    def add_recording(self, profile_id, text, voice, seconds, wav, *,
                      neural_pauses=False, pause_scale=1):
        with self.connect() as db:
            cursor = db.execute(
                """INSERT INTO recordings (profile_id, text, voice, seconds, wav, neural_pauses, pause_scale)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (profile_id, text, voice, seconds, wav, int(neural_pauses), pause_scale),
            )
            return cursor.lastrowid

    def history(self, profile_id):
        with self.connect() as db:
            return db.execute(
                """SELECT id, text, voice, seconds, created_at, neural_pauses, pause_scale FROM recordings
                   WHERE profile_id = ? ORDER BY id DESC""",
                (profile_id,),
            ).fetchall()

    def recording(self, profile_id, recording_id):
        with self.connect() as db:
            return db.execute(
                "SELECT wav, seconds, neural_pauses, pause_scale FROM recordings WHERE profile_id = ? AND id = ?",
                (profile_id, recording_id),
            ).fetchone()

    def delete_recording(self, profile_id, recording_id):
        with self.connect() as db:
            db.execute(
                "DELETE FROM recordings WHERE profile_id = ? AND id = ?",
                (profile_id, recording_id),
            )
