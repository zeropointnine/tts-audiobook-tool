"""The top-level MP4 image box used by ABR v6."""

from dataclasses import dataclass
import json
import os
import struct
from typing import BinaryIO, Sequence
from uuid import UUID

ABR_IMAGE_UUID = UUID("9d15d235-e421-4bcf-aeda-db1bf46ce596").bytes
ABR_IMAGE_LAYOUT_VERSION = 1
ABR_IMAGE_MAX_INDEX_SIZE = 1 << 20


@dataclass(frozen=True)
class ImageBox:
    start: int
    payload_start: int
    end: int


@dataclass(frozen=True)
class TopLevelLayout:
    eof: int
    ends_with_size_zero: bool
    image_box: ImageBox | None


def _read_exact(file: BinaryIO, length: int) -> bytes:
    data = file.read(length)
    if len(data) != length:
        raise ValueError("Truncated MP4 box")
    return data


def scan_top_level(file: BinaryIO) -> TopLevelLayout:
    """Walk headers only, without loading moov, mdat or existing image bytes."""
    eof = file.seek(0, os.SEEK_END)
    offset = 0
    image_box = None
    size_zero = False
    while offset < eof:
        file.seek(offset)
        size, kind = struct.unpack(">I4s", _read_exact(file, 8))
        size_zero = size == 0
        if size_zero:
            size = eof - offset
        elif size == 1:
            size, = struct.unpack(">Q", _read_exact(file, 8))
        end = offset + size
        header_size = file.tell() - offset + (16 if kind == b"uuid" else 0)
        if size < header_size or end > eof:
            raise ValueError(f"Invalid top-level MP4 box size at byte {offset}")
        if kind == b"uuid" and _read_exact(file, 16) == ABR_IMAGE_UUID:
            if size_zero or end != eof:
                raise ValueError("ABR image box must be the last MP4 box and have an explicit size")
            image_box = ImageBox(offset, file.tell(), end)
        offset = end
    return TopLevelLayout(eof, size_zero, image_box)


def _uuid_header(payload_size: int) -> bytes:
    size = 8 + len(ABR_IMAGE_UUID) + payload_size
    if size <= 0xFFFFFFFF:
        return struct.pack(">I4s", size, b"uuid") + ABR_IMAGE_UUID
    return struct.pack(">I4sQ", 1, b"uuid", size + 8) + ABR_IMAGE_UUID


def make_image_box_prefix(images: Sequence[tuple[str, bytes]]) -> bytes:
    """Build only the header and index; image data is written separately."""
    index = []
    ids = set()
    offset = 0
    for image_id, data in images:
        if not image_id or image_id in ids:
            raise ValueError("ABR image IDs must be nonempty and unique")
        if not data:
            raise ValueError(f"ABR image {image_id!r} is empty")
        ids.add(image_id)
        index.append([image_id, offset, len(data)])
        offset += len(data)
    index_bytes = json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(index_bytes) > ABR_IMAGE_MAX_INDEX_SIZE:
        raise ValueError("ABR image index exceeds 1 MiB")
    return (
        _uuid_header(8 + len(index_bytes) + offset)
        + struct.pack(">II", ABR_IMAGE_LAYOUT_VERSION, len(index_bytes))
        + index_bytes
    )


def read_images(file: BinaryIO, box: ImageBox) -> list[tuple[str, bytes]]:
    if box.end - box.payload_start < 8:
        raise ValueError("Truncated ABR image box payload")
    file.seek(box.payload_start)
    layout_version, index_size = struct.unpack(">II", _read_exact(file, 8))
    if layout_version != ABR_IMAGE_LAYOUT_VERSION:
        raise ValueError("Unsupported ABR image box layout version")
    data_size = box.end - file.tell() - index_size
    if index_size > ABR_IMAGE_MAX_INDEX_SIZE or data_size < 0:
        raise ValueError("Invalid ABR image index size")
    index = json.loads(_read_exact(file, index_size).decode("utf-8"))
    if not isinstance(index, list):
        raise ValueError("Invalid ABR image index")
    ids = set()
    expected_offset = 0
    for row in index:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Invalid ABR image index entry")
        image_id, offset, length = row
        if (not isinstance(image_id, str) or not image_id or image_id in ids
                or type(offset) is not int or offset != expected_offset
                or type(length) is not int or not 0 < length <= data_size - offset):
            raise ValueError("Invalid ABR image index entry")
        ids.add(image_id)
        expected_offset += length
    if expected_offset != data_size:
        raise ValueError("ABR image index does not cover the image data")
    return [(image_id, _read_exact(file, length)) for image_id, _, length in index]
