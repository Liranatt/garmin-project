"""Photo ingestion: hashing, EXIF time, storage layout, analysis/thumbnail renditions."""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

try:  # HEIC/HEIF support (iPhone) when available
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pillow_heif = None

ANALYSIS_MAX_PX = 1568
THUMB_MAX_PX = 400
_EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "HEIF": "heic", "HEIC": "heic", "GIF": "gif", "MPO": "jpg"}


def photos_root() -> Path:
    return Path(os.getenv("PHOTOS_DIR") or "data/photos").resolve()


def local_tz() -> tzinfo:
    name = os.getenv("MEAL_TZ")
    if name:
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(name)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo or timezone.utc


def aware(dt: datetime) -> datetime:
    """Naive datetimes are interpreted in the configured local zone."""
    return dt if dt.tzinfo else dt.replace(tzinfo=local_tz())


def exif_taken_at(img: Image.Image) -> Optional[datetime]:
    try:
        exif = img.getexif()
        ifd = exif.get_ifd(0x8769)  # Exif sub-IFD
        raw = ifd.get(0x9003) or ifd.get(0x9004) or exif.get(0x0132)
        if not raw:
            return None
        dt = datetime.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S")
        off = ifd.get(0x9011)  # OffsetTimeOriginal "+02:00"
        if off:
            try:
                sign = -1 if str(off).startswith("-") else 1
                hh, mm = str(off).lstrip("+-").split(":")[:2]
                return dt.replace(tzinfo=timezone(sign * timedelta(hours=int(hh), minutes=int(mm))))
            except Exception:
                pass
        return aware(dt)
    except Exception:
        return None


@dataclass
class Ingested:
    sha256: str
    ext: str
    taken_at: datetime
    width: int
    height: int
    data: bytes
    caption: str = ""
    rel_path: str = ""


def read_image(data: bytes, caption: str = "", now: Optional[datetime] = None) -> Ingested:
    """Validate + extract metadata. Raises ValueError for non-images."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise ValueError(f"not a readable image: {e.__class__.__name__}") from e
    taken = exif_taken_at(img) or aware(now or datetime.now())
    w, h = ImageOps.exif_transpose(img).size
    return Ingested(
        sha256=hashlib.sha256(data).hexdigest(),
        ext=_EXT.get((img.format or "").upper(), "jpg"),
        taken_at=taken, width=w, height=h, data=data, caption=(caption or "").strip(),
    )


def _jpeg(img: Image.Image, max_px: int, dest: Path, quality: int = 85) -> None:
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    img.save(tmp, format="JPEG", quality=quality)
    os.replace(tmp, dest)


def store(ing: Ingested) -> str:
    """Write original + analysis JPEG under PHOTOS_DIR/YYYY/MM/DD. Returns relative path."""
    day = ing.taken_at.astimezone(local_tz())
    rel = f"{day:%Y/%m/%d}/{ing.sha256}.{ing.ext}"
    root = photos_root()
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(ing.data)
    ana = analysis_path(rel)
    if not ana.exists():
        _jpeg(Image.open(io.BytesIO(ing.data)), ANALYSIS_MAX_PX, ana)
    ing.rel_path = rel
    return rel


def analysis_path(rel: str) -> Path:
    p = photos_root() / rel
    return p.with_name(p.stem + ".analysis.jpg")


def thumb_path(rel: str) -> Path:
    """Thumbnail (generated lazily from the analysis rendition)."""
    p = photos_root() / rel
    t = p.with_name(p.stem + ".thumb.jpg")
    if not t.exists():
        src = analysis_path(rel)
        _jpeg(Image.open(src if src.exists() else p), THUMB_MAX_PX, t, quality=80)
    return t


def full_path(rel: str) -> Path:
    """Original when browser-displayable, else the JPEG rendition (HEIC)."""
    p = photos_root() / rel
    return analysis_path(rel) if p.suffix.lower() in (".heic", ".heif") else p
