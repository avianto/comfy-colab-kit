from __future__ import annotations

import io
import posixpath
import re
from datetime import datetime, timezone

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_REPEATED_UNDERSCORES = re.compile(r"_{2,}")


class ZipSink(io.RawIOBase):
    """Write-only buffer for zipfile.ZipFile; drain() hands the bytes to a stream.

    It cannot seek, so zipfile writes data descriptors instead of rewinding.
    """

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[bytes] = []
        self._position = 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        chunk = bytes(data)
        self._parts.append(chunk)
        self._position += len(chunk)
        return len(chunk)

    def tell(self) -> int:
        return self._position

    def drain(self) -> bytes:
        out = b"".join(self._parts)
        self._parts.clear()
        return out


def sanitize_filename(name: str, fallback: str = "output.bin") -> str:
    segments = [s for s in re.split(r"[/\\]", name or "") if s]
    base = segments[-1] if segments else ""
    base = _REPEATED_UNDERSCORES.sub("_", _UNSAFE_CHARS.sub("_", base.lstrip(".")))
    base = base.lstrip("._")
    return base or fallback


def flat_entry_name(
    profile_id: str, created_at: float | None, job_id: str, filename: str, seen: set[str]
) -> str:
    day = (
        datetime.fromtimestamp(float(created_at), tz=timezone.utc).strftime("%Y%m%d")
        if created_at is not None
        else "00000000"
    )
    name = "_".join((
        sanitize_filename(profile_id, "profile"),
        day,
        sanitize_filename(job_id.removeprefix("job_")[:8], "job"),
        sanitize_filename(filename),
    ))
    stem, ext = posixpath.splitext(name)
    candidate = name
    counter = 2
    while candidate.lower() in seen:
        candidate = f"{stem}_{counter}{ext}"
        counter += 1
    seen.add(candidate.lower())
    return candidate
