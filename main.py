"""Entry point server FastAPI & WebSocket untuk IsyaratKu."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from core.auth import AdminAuthManager, SESSION_COOKIE_NAME, SESSION_TTL_SECONDS
from core.detector import SignLanguageDetector
from core.storage import StorageManager
from scripts.record_dataset import sanitize_label_folder, save_clip_to_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("isyaratku.main")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
KAMUS_IMG_DIR = STATIC_DIR / "images" / "kamus"
DATASET_DIR.mkdir(parents=True, exist_ok=True)
KAMUS_IMG_DIR.mkdir(parents=True, exist_ok=True)
_training_lock = asyncio.Lock()

storage = StorageManager(data_dir=DATA_DIR)
auth_manager = AdminAuthManager(data_dir=DATA_DIR)
initial_settings = storage.get_settings()
detector = SignLanguageDetector(
    models_dir=MODELS_DIR,
    preferred_model_path=initial_settings.get("model_path"),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Server IsyaratKu aktif. Status model: %s", detector.get_status()["message"])
    yield
    detector.close()
    logger.info("Server IsyaratKu dihentikan dengan bersih.")


app = FastAPI(
    title="IsyaratKu API",
    description="Backend Computer Vision & Penerjemah Bahasa Isyarat Indonesia (SIBI & BISINDO)",
    version="1.0.0",
    lifespan=lifespan,
)

_extra_cors = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        *_extra_cors,
    ],
    allow_origin_regex=r"^https://([a-z0-9-]+\.)?vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ----------------------------------------------------------------------
# Skema Request / Response (Pydantic)
# ----------------------------------------------------------------------
class HistoryCreate(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Teks hasil terjemahan")
    mode: Literal["BISINDO", "SIBI"] = Field(default="BISINDO", description="Mode bahasa isyarat")


class SettingsUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=100)
    institution: str | None = Field(default=None, max_length=120)
    avatar_color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    default_mode: Literal["BISINDO", "SIBI"] | None = None
    tts_voice: str | None = Field(default=None, max_length=200)
    tts_rate: float | None = Field(default=None, ge=0.5, le=1.5)
    tts_pitch: float | None = Field(default=None, ge=0.5, le=1.5)
    auto_speak: bool | None = None
    backend_url: str | None = Field(default=None, max_length=300, pattern=r"^https?://.+")
    model_path: str | None = Field(default=None, max_length=300)
    confidence_threshold: float | None = Field(default=None, ge=0.3, le=0.95)


class DatasetFrameRequest(BaseModel):
    frame: str = Field(..., min_length=10, max_length=1_500_000)


class DatasetSaveRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    frames: list[dict[str, Any]] = Field(..., min_length=5, max_length=120)


class DatasetTrainRequest(BaseModel):
    include_base_csv: bool = Field(default=True)


class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class AdminPasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=6, max_length=128)


# ----------------------------------------------------------------------
# Helper & Dependency Autentikasi Admin
# ----------------------------------------------------------------------
def _extract_session_token(request: Request) -> str | None:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip() or None
    return None


def get_optional_admin(request: Request) -> dict[str, Any] | None:
    return auth_manager.verify_session(_extract_session_token(request))


def require_admin(request: Request) -> dict[str, Any]:
    session = get_optional_admin(request)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akses khusus Admin. Silakan login sebagai Admin terlebih dahulu.",
        )
    return session


# ----------------------------------------------------------------------
# Routes Autentikasi Admin
# ----------------------------------------------------------------------
@app.get("/api/auth/me")
async def auth_me(request: Request) -> dict:
    """Mengecek apakah pengguna saat ini sedang dalam sesi Admin aktif."""
    session = get_optional_admin(request)
    return {
        "is_admin": session is not None,
        "username": session["username"] if session else None,
    }


@app.post("/api/auth/login")
async def auth_login(payload: AdminLoginRequest, request: Request, response: Response) -> dict:
    """Login ke Mode Admin dan menyetel cookie sesi HttpOnly."""
    client_ip = request.client.host if request.client else "local"
    token, err = auth_manager.authenticate(payload.username, payload.password, client_key=client_ip)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=err or "Username atau password Admin salah.",
        )

    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="none" if is_https else "lax",
        secure=is_https,
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )
    return {"success": True, "is_admin": True, "username": payload.username.strip()}


@app.post("/api/auth/logout")
async def auth_logout(request: Request, response: Response) -> dict:
    """Keluar dari Mode Admin dan menghapus cookie sesi."""
    auth_manager.revoke_session(_extract_session_token(request))
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        samesite="none" if is_https else "lax",
        secure=is_https,
    )
    return {"success": True, "is_admin": False}


@app.post("/api/auth/change-password")
async def auth_change_password(
    payload: AdminPasswordChangeRequest,
    _admin: dict = Depends(require_admin),
) -> dict:
    """Mengubah password akun Admin yang sedang aktif."""
    ok, msg = auth_manager.change_password(payload.current_password, payload.new_password)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
    return {"success": True, "message": msg}


# ----------------------------------------------------------------------
# Routes Frontend & Health
# ----------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request) -> HTMLResponse:
    """Merender Single-Page Dashboard UI IsyaratKu dengan cache-busting aset statis."""
    js_path = STATIC_DIR / "js" / "app.js"
    css_path = STATIC_DIR / "css" / "custom.css"
    asset_v = max(
        int(js_path.stat().st_mtime) if js_path.exists() else 1,
        int(css_path.stat().st_mtime) if css_path.exists() else 1,
    )
    return templates.TemplateResponse(request, "index.html", {"asset_v": asset_v})


@app.get("/api/health")
async def health_check() -> dict:
    """Mengecek status server Python & keberadaan file model CV.

    Jika model belum termuat di memori, otomatis pindai ulang direktori `models/`
    agar model baru langsung terdeteksi tanpa harus restart server.
    """
    if not detector.model_loaded:
        current_path = storage.get_settings().get("model_path")
        detector.load_model(current_path)
    return detector.get_status()


# ----------------------------------------------------------------------
# WebSocket Real-Time Translation
# ----------------------------------------------------------------------
@app.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket) -> None:
    """Menerima frame base64 dari webcam untuk diproses MediaPipe + Classifier."""
    await websocket.accept()
    if not detector.model_loaded:
        detector.load_model(storage.get_settings().get("model_path"))
    await websocket.send_json(
        {
            "type": "status",
            **detector.get_status(),
        }
    )

    try:
        while True:
            payload = await websocket.receive_json()
            if not isinstance(payload, dict):
                continue

            msg_type = payload.get("type", "frame")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong", **detector.get_status()})
                continue

            frame_b64 = str(payload.get("frame", ""))
            mode = str(payload.get("mode", "BISINDO"))
            settings = storage.get_settings()
            try:
                threshold = float(
                    payload.get(
                        "confidence_threshold",
                        settings.get("confidence_threshold", 0.75),
                    )
                )
            except (TypeError, ValueError):
                threshold = 0.75
            threshold = max(0.3, min(0.95, threshold))

            result = await asyncio.to_thread(
                detector.process_frame,
                frame_b64,
                mode,
                threshold,
            )
            await websocket.send_json({"type": "result", **result})
    except WebSocketDisconnect:
        logger.info("Koneksi WebSocket /ws/translate ditutup oleh klien.")
    except Exception as exc:
        logger.warning("Koneksi WebSocket /ws/translate berakhir karena kesalahan: %s", exc)


# ----------------------------------------------------------------------
# Routes Riwayat Terjemahan
# ----------------------------------------------------------------------
@app.get("/api/history")
async def get_history() -> list[dict]:
    """Mengambil seluruh daftar riwayat terjemahan."""
    return storage.get_history()


@app.post("/api/history", status_code=status.HTTP_201_CREATED)
async def create_history(payload: HistoryCreate) -> dict:
    """Menyimpan item terjemahan baru."""
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Teks terjemahan tidak boleh kosong.",
        )
    return storage.add_history(text=cleaned, mode=payload.mode)


@app.delete("/api/history/{item_id}")
async def delete_history_item(item_id: str) -> dict:
    """Menghapus satu item riwayat berdasarkan ID."""
    deleted = storage.delete_history(item_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Item riwayat tidak ditemukan.",
        )
    return {"success": True}


@app.delete("/api/history")
async def clear_all_history() -> dict:
    """Menghapus seluruh riwayat terjemahan."""
    deleted_count = storage.clear_history()
    return {"success": True, "deleted_count": deleted_count}


# ----------------------------------------------------------------------
# Routes Pengaturan
# ----------------------------------------------------------------------
@app.get("/api/settings")
async def get_settings() -> dict:
    """Mengambil konfigurasi profil & preferensi suara."""
    return storage.get_settings()


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate, request: Request) -> dict:
    """Memperbarui konfigurasi profil & TTS (pengguna), serta konfigurasi model CV (khusus Admin)."""
    updates = payload.model_dump(exclude_none=True)
    is_admin = get_optional_admin(request) is not None
    if not is_admin:
        # Pengguna umum tidak diizinkan mengubah konfigurasi teknis backend/model server
        updates.pop("model_path", None)
        updates.pop("backend_url", None)

    updated = storage.save_settings(updates)
    if is_admin and "model_path" in updates:
        detector.load_model(updated.get("model_path"))
    return updated


# ----------------------------------------------------------------------
# Routes Admin Perekam Dataset (dataset/<label>/) & Training Model
# ----------------------------------------------------------------------
@app.get("/api/dataset")
async def list_recorded_dataset(_admin: dict = Depends(require_admin)) -> dict:
    """Mengambil ringkasan seluruh folder label yang tersimpan di dataset/."""
    items: list[dict[str, Any]] = []
    total_clips = 0
    total_frames = 0

    for subdir in sorted(DATASET_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        json_files = sorted(subdir.glob("sample_*.json"))
        if not json_files:
            continue

        display_label = subdir.name.replace("_", " ")
        frames_sum = 0
        latest_ts = ""
        for jf in json_files:
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if data.get("label"):
                    display_label = str(data["label"])
                frames_sum += int(data.get("frame_count", len(data.get("frames", []))))
                rec_at = str(data.get("recorded_at", ""))
                if rec_at > latest_ts:
                    latest_ts = rec_at
            except Exception:
                continue

        total_clips += len(json_files)
        total_frames += frames_sum
        items.append(
            {
                "label": display_label,
                "folder": subdir.name,
                "path": f"dataset/{subdir.name}/",
                "clips": len(json_files),
                "total_frames": frames_sum,
                "has_csv": (subdir / "landmarks.csv").exists(),
                "updated_at": latest_ts,
            }
        )

    return {
        "dataset_dir": "dataset/",
        "total_labels": len(items),
        "total_clips": total_clips,
        "total_frames": total_frames,
        "items": items,
    }


@app.post("/api/dataset/extract-frame")
async def extract_dataset_frame(
    payload: DatasetFrameRequest,
    _admin: dict = Depends(require_admin),
) -> dict:
    """Mengekstrak 21 koordinat tangan (x, y, z) & 129 fitur dari 1 frame webcam."""
    return await asyncio.to_thread(detector.extract_frame_for_dataset, payload.frame)


@app.post("/api/dataset/save", status_code=status.HTTP_201_CREATED)
async def save_recorded_clip(
    payload: DatasetSaveRequest,
    _admin: dict = Depends(require_admin),
) -> dict:
    """Menyimpan 1 klip gerakan (default 30 frame) ke dataset/<label>/ (JSON + CSV)."""
    cleaned_label = payload.label.strip()
    if not cleaned_label:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Nama label tidak boleh kosong.",
        )

    valid_frames: list[dict[str, Any]] = []
    for idx, fr in enumerate(payload.frames):
        hands_xyz = fr.get("hands_xyz")
        feats = fr.get("features_129")
        if not isinstance(hands_xyz, list) or not isinstance(feats, list) or len(feats) != 129:
            continue
        valid_frames.append(
            {
                "frame_index": idx,
                "hand_count": int(fr.get("hand_count", len(hands_xyz))),
                "hands_xyz": hands_xyz,
                "features_129": feats,
            }
        )

    if len(valid_frames) < 5:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Jumlah frame valid dengan tangan terdeteksi terlalu sedikit (minimal 5 frame).",
        )

    json_path, csv_path = await asyncio.to_thread(
        save_clip_to_dataset,
        cleaned_label,
        valid_frames,
        DATASET_DIR,
    )
    folder = sanitize_label_folder(cleaned_label)
    return {
        "success": True,
        "label": cleaned_label,
        "folder": folder,
        "frame_count": len(valid_frames),
        "json_file": f"dataset/{folder}/{json_path.name}",
        "csv_file": f"dataset/{folder}/{csv_path.name}",
    }


@app.delete("/api/dataset/{folder_name}")
async def delete_dataset_label(
    folder_name: str,
    _admin: dict = Depends(require_admin),
) -> dict:
    """Menghapus folder label rekaman dari direktori dataset/."""
    safe_folder = sanitize_label_folder(folder_name)
    target = (DATASET_DIR / safe_folder).resolve()
    root = DATASET_DIR.resolve()
    if not target.is_relative_to(root) or target == root or not target.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Folder label dataset tidak ditemukan.",
        )
    shutil.rmtree(target)
    return {"success": True, "deleted_folder": safe_folder}


@app.post("/api/dataset/train")
async def train_model_from_dataset(
    payload: DatasetTrainRequest,
    _admin: dict = Depends(require_admin),
) -> dict:
    """Melatih ulang model CV dari folder dataset/ (opsional digabung dengan dataset dasar)."""
    from scripts.train_model import train_model_pipeline

    if _training_lock.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Pelatihan model sedang berlangsung. Mohon tunggu hingga selesai.",
        )

    async with _training_lock:
        try:
            summary = await asyncio.to_thread(
                train_model_pipeline,
                DATA_DIR / "dataset_landmarks.csv",
                DATASET_DIR,
                payload.include_base_csv,
                MODELS_DIR / "isyarat_model.pkl",
                220,
                5,
                0.2,
                True,
                False,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.error("Gagal melatih model dari API: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Gagal melatih model: {exc}",
            ) from exc

        # Muat ulang model yang baru dilatih langsung ke detector aktif
        detector.load_model(summary["model_file"])
        return {
            "success": True,
            **summary,
            "detector_status": detector.get_status(),
        }


# ----------------------------------------------------------------------
# Routes Media (Foto & Video) Kustom Kamus Isyarat (static/images/kamus/)
# ----------------------------------------------------------------------
ALLOWED_KAMUS_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_KAMUS_VIDEO_EXTS = {".mp4", ".webm", ".mov"}
ALLOWED_KAMUS_EXTS = ALLOWED_KAMUS_IMAGE_EXTS | ALLOWED_KAMUS_VIDEO_EXTS


def _validate_media_magic_bytes(raw_bytes: bytes, ext: str) -> bool:
    """Verifikasi header magic bytes file gambar/video untuk mencegah upload file palsu."""
    if len(raw_bytes) < 12:
        return False
    if ext in {".jpg", ".jpeg"}:
        return raw_bytes.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    if ext == ".webp":
        return raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP"
    if ext in {".mp4", ".mov"}:
        return b"ftyp" in raw_bytes[:32] or raw_bytes[4:8] in {b"moov", b"mdat", b"wide", b"free"}
    if ext == ".webm":
        return raw_bytes.startswith(b"\x1a\x45\xdf\xa3")
    return False


@app.get("/api/kamus/images")
async def list_kamus_images() -> dict:
    """Memindai foto & video yang tersedia di static/images/kamus/ untuk semua item kamus."""
    images: dict[str, dict[str, str]] = {}
    if KAMUS_IMG_DIR.exists():
        for media_file in sorted(KAMUS_IMG_DIR.iterdir()):
            ext = media_file.suffix.lower()
            if media_file.is_file() and ext in ALLOWED_KAMUS_EXTS:
                key = media_file.stem.lower()
                mtime = int(media_file.stat().st_mtime)
                media_type = "video" if ext in ALLOWED_KAMUS_VIDEO_EXTS else "image"
                images[key] = {
                    "url": f"/static/images/kamus/{media_file.name}?v={mtime}",
                    "type": media_type,
                }
    return {"images": images}


@app.post("/api/kamus/images/{item_id}")
async def upload_kamus_image(
    item_id: str,
    file: UploadFile = File(...),
    _admin: dict = Depends(require_admin),
) -> dict:
    """Unggah atau ganti foto/video peragaan untuk satu kartu di Kamus Isyarat."""
    safe_id = "".join(ch for ch in item_id.lower() if ch.isalnum() or ch in {"-", "_"}).strip("-_")
    if not safe_id or len(safe_id) > 64:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="ID item kamus tidak valid.")

    orig_ext = Path(file.filename or "media.jpg").suffix.lower()
    if orig_ext not in ALLOWED_KAMUS_EXTS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Format file harus JPG, PNG, WEBP, MP4, WEBM, atau MOV.",
        )

    is_video = orig_ext in ALLOWED_KAMUS_VIDEO_EXTS
    max_bytes = 25 * 1024 * 1024 if is_video else 8 * 1024 * 1024

    raw_bytes = await file.read()
    if not raw_bytes or len(raw_bytes) > max_bytes:
        limit_mb = 25 if is_video else 8
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Ukuran file kosong atau melebihi batas {limit_mb} MB.",
        )

    if not _validate_media_magic_bytes(raw_bytes, orig_ext):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Konten file tidak cocok dengan format gambar/video yang valid.",
        )

    # Hapus file media lama dengan ID sama (foto atau video) agar tidak dobel
    for ext in ALLOWED_KAMUS_EXTS:
        old_file = KAMUS_IMG_DIR / f"{safe_id}{ext}"
        if old_file.exists():
            old_file.unlink()

    target = (KAMUS_IMG_DIR / f"{safe_id}{orig_ext}").resolve()
    if not target.is_relative_to(KAMUS_IMG_DIR.resolve()):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Path tidak diizinkan.")

    target.write_bytes(raw_bytes)
    mtime = int(target.stat().st_mtime)
    media_url = f"/static/images/kamus/{target.name}?v={mtime}"
    media_type = "video" if is_video else "image"
    return {
        "success": True,
        "item_id": safe_id,
        "image_url": media_url,
        "media_url": media_url,
        "media_type": media_type,
    }
