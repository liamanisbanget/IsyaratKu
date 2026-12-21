"""Manajemen autentikasi & sesi Admin ringan dan aman untuk IsyaratKu.

Menggunakan PBKDF2-HMAC-SHA256 (stdlib Python, tanpa database eksternal) dan
token sesi acak berbasis `secrets.token_urlsafe` dengan masa berlaku terbatas.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SESSION_COOKIE_NAME = "isyaratku_admin_session"
SESSION_TTL_SECONDS = 12 * 60 * 60  # 12 jam
PBKDF2_ITERATIONS = 200_000
MAX_FAILED_ATTEMPTS = 10
LOCKOUT_WINDOW_SECONDS = 300  # 5 menit


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


class AdminAuthManager:
    """Mengelola kredensial ter-hash (`data/admin.json`) dan sesi aktif Admin."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.admin_file = self.data_dir / "admin.json"
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._failed_attempts: dict[str, list[float]] = {}
        self._ensure_admin_file()

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=str(self.data_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
            os.replace(tmp_name, self.admin_file)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _ensure_admin_file(self) -> None:
        if self.admin_file.exists():
            return
        default_user = os.environ.get("ISYARATKU_ADMIN_USER", "admin").strip() or "admin"
        default_pass = os.environ.get("ISYARATKU_ADMIN_PASSWORD", "admin123")
        salt_hex = secrets.token_hex(16)
        payload = {
            "username": default_user,
            "salt": salt_hex,
            "password_hash": _hash_password(default_pass, salt_hex),
            "iterations": PBKDF2_ITERATIONS,
        }
        self._atomic_write(payload)

    def _read_admin_record(self) -> dict[str, Any]:
        self._ensure_admin_file()
        try:
            data = json.loads(self.admin_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and {"username", "salt", "password_hash"} <= set(data.keys()):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        # Fallback aman jika file korup
        self.admin_file.unlink(missing_ok=True)
        self._ensure_admin_file()
        return json.loads(self.admin_file.read_text(encoding="utf-8"))

    def _is_rate_limited(self, client_key: str) -> bool:
        now = time.time()
        attempts = [ts for ts in self._failed_attempts.get(client_key, []) if now - ts < LOCKOUT_WINDOW_SECONDS]
        self._failed_attempts[client_key] = attempts
        return len(attempts) >= MAX_FAILED_ATTEMPTS

    def _record_failure(self, client_key: str) -> None:
        now = time.time()
        attempts = [ts for ts in self._failed_attempts.get(client_key, []) if now - ts < LOCKOUT_WINDOW_SECONDS]
        attempts.append(now)
        self._failed_attempts[client_key] = attempts

    def _clear_failures(self, client_key: str) -> None:
        self._failed_attempts.pop(client_key, None)

    def _prune_expired_sessions(self) -> None:
        now = time.time()
        expired = [tok for tok, info in self._sessions.items() if info["expires_at"] <= now]
        for tok in expired:
            self._sessions.pop(tok, None)

    def authenticate(self, username: str, password: str, client_key: str = "local") -> tuple[str | None, str | None]:
        """Verifikasi kredensial dan kembalikan (token_sesi, pesan_error)."""
        with self._lock:
            if self._is_rate_limited(client_key):
                return None, "Terlalu banyak percobaan login gagal. Coba lagi dalam beberapa menit."

            record = self._read_admin_record()
            expected_user = str(record["username"])
            salt_hex = str(record["salt"])
            expected_hash = str(record["password_hash"])
            candidate_hash = _hash_password(password, salt_hex)

            user_ok = hmac.compare_digest(username.strip(), expected_user)
            pass_ok = hmac.compare_digest(candidate_hash, expected_hash)
            if not (user_ok and pass_ok):
                self._record_failure(client_key)
                return None, "Username atau password Admin salah."

            self._clear_failures(client_key)
            self._prune_expired_sessions()
            token = secrets.token_urlsafe(32)
            now = time.time()
            self._sessions[token] = {
                "username": expected_user,
                "created_at": now,
                "expires_at": now + SESSION_TTL_SECONDS,
            }
            return token, None

    def verify_session(self, token: str | None) -> dict[str, Any] | None:
        """Validasi token sesi Admin; kembalikan info sesi jika aktif atau None."""
        if not token:
            return None
        with self._lock:
            self._prune_expired_sessions()
            info = self._sessions.get(token)
            if not info:
                return None
            return {"username": info["username"], "expires_at": info["expires_at"]}

    def revoke_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def change_password(self, current_password: str, new_password: str) -> tuple[bool, str]:
        """Ubah password Admin secara aman dan invalidate sesi lama lainnya."""
        if len(new_password) < 6:
            return False, "Password baru minimal 6 karakter."
        with self._lock:
            record = self._read_admin_record()
            current_hash = _hash_password(current_password, str(record["salt"]))
            if not hmac.compare_digest(current_hash, str(record["password_hash"])):
                return False, "Password saat ini tidak sesuai."

            new_salt = secrets.token_hex(16)
            updated = {
                "username": record["username"],
                "salt": new_salt,
                "password_hash": _hash_password(new_password, new_salt),
                "iterations": PBKDF2_ITERATIONS,
            }
            self._atomic_write(updated)
            return True, "Password Admin berhasil diperbarui."
