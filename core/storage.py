"""Manajemen penyimpanan lokal berbasis JSON untuk riwayat terjemahan dan pengaturan."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_SETTINGS: dict[str, Any] = {
    "full_name": "Pengguna IsyaratKu",
    "institution": "Umum",
    "avatar_color": "#2563EB",
    "default_mode": "BISINDO",
    "tts_voice": "",
    "tts_rate": 1.0,
    "tts_pitch": 1.0,
    "auto_speak": False,
    "backend_url": "http://localhost:8000",
    "model_path": "models/isyarat_model.h5",
    "confidence_threshold": 0.75,
}


class StorageManager:
    """Thread-safe JSON persistence manager untuk data/history.json dan data/settings.json."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = self.data_dir / "history.json"
        self.settings_file = self.data_dir / "settings.json"
        self._lock = threading.Lock()
        self._ensure_files()

    def _ensure_files(self) -> None:
        if not self.history_file.exists():
            self._atomic_write(self.history_file, [])
        if not self.settings_file.exists():
            self._atomic_write(self.settings_file, dict(DEFAULT_SETTINGS))

    def _atomic_write(self, path: Path, payload: Any) -> None:
        """Tulis JSON secara atomik agar mencegah file korup saat akses konkuren."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _read_json(self, path: Path, fallback: Any) -> Any:
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return fallback

    # ------------------------------------------------------------------
    # Riwayat Terjemahan
    # ------------------------------------------------------------------
    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            items = self._read_json(self.history_file, [])
            if not isinstance(items, list):
                return []
            return sorted(
                items,
                key=lambda item: item.get("timestamp", ""),
                reverse=True,
            )

    def add_history(self, text: str, mode: str = "BISINDO") -> dict[str, Any]:
        cleaned_text = text.strip()
        normalized_mode = mode.upper() if mode.upper() in {"BISINDO", "SIBI"} else "BISINDO"
        item = {
            "id": str(uuid.uuid4()),
            "text": cleaned_text,
            "mode": normalized_mode,
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
        }
        with self._lock:
            items = self._read_json(self.history_file, [])
            if not isinstance(items, list):
                items = []
            items.insert(0, item)
            self._atomic_write(self.history_file, items)
        return item

    def delete_history(self, item_id: str) -> bool:
        with self._lock:
            items = self._read_json(self.history_file, [])
            if not isinstance(items, list):
                return False
            new_items = [item for item in items if item.get("id") != item_id]
            if len(new_items) == len(items):
                return False
            self._atomic_write(self.history_file, new_items)
            return True

    def clear_history(self) -> int:
        with self._lock:
            items = self._read_json(self.history_file, [])
            count = len(items) if isinstance(items, list) else 0
            self._atomic_write(self.history_file, [])
            return count

    # ------------------------------------------------------------------
    # Pengaturan Aplikasi
    # ------------------------------------------------------------------
    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            stored = self._read_json(self.settings_file, {})
            if not isinstance(stored, dict):
                stored = {}
            merged = dict(DEFAULT_SETTINGS)
            merged.update(stored)
            return merged

    def save_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self._read_json(self.settings_file, {})
            if not isinstance(current, dict):
                current = {}
            merged = dict(DEFAULT_SETTINGS)
            merged.update(current)
            for key, value in updates.items():
                if key in DEFAULT_SETTINGS and value is not None:
                    merged[key] = value
            self._atomic_write(self.settings_file, merged)
            return merged
