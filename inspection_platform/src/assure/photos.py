"""Reads the size of a JPEG or PNG and removes private data (place, device, comments) without decoding the picture.

The website therefore needs no picture library. Whether the picture can really be opened is found out by the worker.
A turned photo keeps only the note how it is turned; sizes are those of the upright photo.
"""

import hashlib
import struct
import zlib
from dataclasses import dataclass

LARGEST = 15_000_000  # bytes
MOST_PIXELS = 50_000_000
SIDES = range(32, 12_001)
FRAMES = {*range(0xC0, 0xD0)} - {0xC4, 0xC8, 0xCC}  # the segments of a JPEG that hold its size
PNG = b"\x89PNG\r\n\x1a\n"
PNG_KEPT = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT", b"pHYs"}


class BadPhotoError(ValueError):
    """The text is meant for the person who sent the photo."""


@dataclass(frozen=True)
class Photo:
    content: bytes
    mime: str
    width: int
    height: int
    changes: str | None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


def _orientation(exif: bytes) -> int:
    """1 to 8, or 1 if the note is missing or broken."""
    order = {b"II": "<", b"MM": ">"}.get(exif[:2])
    try:
        if order is None:
            return 1
        start = struct.unpack_from(order + "I", exif, 4)[0]
        for k in range(struct.unpack_from(order + "H", exif, start)[0]):
            tag, kind, _, value = struct.unpack_from(order + "HHIH", exif, start + 2 + 12 * k)
            if tag == 0x0112 and kind == 3:
                return value if 1 <= value <= 8 else 1
    except struct.error:
        pass
    return 1


def _turned(value: int) -> bytes:
    """The smallest Exif segment: only how the photo is turned."""
    note = b"Exif\0\0MM\0*" + struct.pack(">IHHHIHHI", 8, 1, 0x0112, 3, 1, value, 0, 0)
    return b"\xff\xe1" + struct.pack(">H", len(note) + 2) + note


def _jpeg(data: bytes) -> tuple[bytes, int, int]:
    parts, at, turned, ended = [data[:2]], 2, 1, False
    size: tuple[int, int] | None = None
    while at + 4 <= len(data) or data[at : at + 2] == b"\xff\xd9":
        if data[at] != 0xFF:
            raise BadPhotoError("The photo is damaged.")
        mark = data[at + 1]
        if mark == 0xFF:  # a filler
            at += 1
            continue
        if mark == 0xD9:
            parts.append(data[at : at + 2])  # what comes after the end is left out
            ended = True
            break
        length = struct.unpack_from(">H", data, at + 2)[0]
        end = at + 2 + length
        if length < 2 or end > len(data):
            break
        inside = data[at + 4 : end]
        if mark in FRAMES and size is None and len(inside) >= 5:
            size = struct.unpack_from(">HH", inside, 1)
        if mark == 0xE1 and inside.startswith(b"Exif\0\0"):
            turned = _orientation(inside[6:])
        private = mark == 0xFE or (0xE1 <= mark <= 0xEF and mark != 0xEE)
        if not private or (mark == 0xE2 and inside.startswith(b"ICC_PROFILE\0")):
            parts.append(data[at:end])
        if mark == 0xDA:  # the picture itself: up to the next real mark
            start = end
            while (end := data.find(b"\xff", end)) >= 0 and end + 1 < len(data):
                if data[end + 1] != 0 and not 0xD0 <= data[end + 1] <= 0xD7:
                    break
                end += 2
            if end < 0 or end + 1 >= len(data):
                break
            parts.append(data[start:end])
        at = end
    if size is None or not ended:
        raise BadPhotoError("The photo is not complete.")
    if turned != 1:
        parts.insert(1, _turned(turned))
    height, width = size
    if turned >= 5:
        width, height = height, width
    return b"".join(parts), width, height


def _png(data: bytes) -> tuple[bytes, int, int]:
    parts, at = [PNG], len(PNG)
    size: tuple[int, int] | None = None
    while at + 12 <= len(data):
        length, name = struct.unpack_from(">I4s", data, at)
        end = at + 12 + length
        if end > len(data) or zlib.crc32(data[at + 4 : end - 4]) != struct.unpack_from(">I", data, end - 4)[0]:
            raise BadPhotoError("The photo is damaged.")
        if name == b"IHDR" and length >= 8:
            size = struct.unpack_from(">II", data, at + 8)
        if name in PNG_KEPT:
            parts.append(data[at:end])
        if name == b"IEND" and size:
            return b"".join(parts), size[0], size[1]
        at = end
    raise BadPhotoError("The photo is not complete.")


def read_photo(data: bytes) -> Photo:
    if len(data) > LARGEST:
        raise BadPhotoError(f"The photo is larger than {LARGEST // 1_000_000} MB.")
    if data.startswith(b"\xff\xd8\xff"):
        mime, (content, width, height) = "image/jpeg", _jpeg(data)
    elif data.startswith(PNG):
        mime, (content, width, height) = "image/png", _png(data)
    else:
        raise BadPhotoError("Only JPEG and PNG photos can be used.")
    if width not in SIDES or height not in SIDES or width * height > MOST_PIXELS:
        raise BadPhotoError(
            f"The photo is {width} x {height} pixels. Each side needs 32 to 12,000, and 50 million in all."
        )
    return Photo(content, mime, width, height, None if content == data else "place, device and comments removed")
