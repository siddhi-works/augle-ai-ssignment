"""Small real pictures without a picture library: a PNG made here and the frame of a JPEG."""

import struct
import zlib


def chunk(name: bytes, content: bytes) -> bytes:
    return struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))


def png(width: int = 100, height: int = 80, shade: int = 0, extra: bytes = b"") -> bytes:
    rows = (b"\0" + bytes([shade]) * width) * height
    head = chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + head + extra + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def segment(mark: int, content: bytes) -> bytes:
    return bytes([0xFF, mark]) + struct.pack(">H", len(content) + 2) + content


def exif(turned: int, order: str = "<", place: bytes = b"GPS 15.49 N") -> bytes:
    head = (b"II" if order == "<" else b"MM") + struct.pack(order + "HI", 42, 8)
    note = struct.pack(order + "HHHIHH", 1, 0x0112, 3, 1, turned, 0) + struct.pack(order + "I", 0)
    return segment(0xE1, b"Exif\0\0" + head + note + place)


def jpeg(width: int = 100, height: int = 80, before: bytes = b"", after: bytes = b"") -> bytes:
    """Not a picture one can open, but with every part that is read before the worker opens it."""
    frame = segment(0xC0, struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\0")
    return (
        b"\xff\xd8"
        + before
        + frame
        + segment(0xDA, b"\x01\x01\0\0\x3f\0")
        + b"\x12\xff\x00\x34\xff\xd0\x56\xff\xd9"
        + after
    )
