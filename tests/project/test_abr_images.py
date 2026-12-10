"""ABR display images: JSON overlay, container storage (MP4 UUID / FLAC blocks) and export building."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
from uuid import UUID

from mutagen.mp4 import MP4, MP4FreeForm
import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from tts_audiobook_tool.app_types import EpubImageSize
from tts_audiobook_tool.app_types.app_metadata import AbrImageBlob, AppMetadata, AppMetadataImage
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import ABR_VERSION, APP_META_MP4_MEAN
from tts_audiobook_tool.project_support.abr_images_util import make_abr_images
from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil

DEMO_M4A = Path(__file__).resolve().parents[2] / "browser_player" / "waves-chatterbox.abr.m4a"


def image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (300, 400)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format=fmt)
    return buffer.getvalue()


def make_meta(images: tuple[AppMetadataImage, ...] = ()) -> AppMetadata:
    return AppMetadata(
        timed_phrases=[TimedPhrase.make_using(Phrase("One.", Reason.SENTENCE), 0.0, 1.0)],
        title="T",
        version=5,
        bookmark_indices=[],
        raw_text="",
        has_break_audio=False,
        project_snapshot={},
        sections=[],
        type="generated",
        images=images,
    )


IMAGE = AppMetadataImage("img-0001", 0, "before", "image/jpeg", 300, 400)


def test_overlay_round_trips_and_is_omitted_when_empty() -> None:
    assert "images" not in json.loads(make_meta().to_json_string())
    loaded = AppMetadata.get_from_json_string(make_meta((IMAGE,)).to_json_string())
    assert isinstance(loaded, AppMetadata)
    assert loaded.images == (IMAGE,)


def test_malformed_overlay_entries_are_dropped_not_errors() -> None:
    # Images are optional display data, so bad entries never reject the payload
    payload = json.loads(make_meta((IMAGE,)).to_json_string())
    payload["images"] += [
        {"id": "img-2", "leaf_index": -1, "position": "before", "mime": "image/png", "width": 1, "height": 1},
        {"id": "img-3", "leaf_index": 0, "position": "middle", "mime": "image/png", "width": 1, "height": 1},
        {"id": "img-4", "leaf_index": True, "position": "after", "mime": "image/png", "width": 1, "height": 1},
        "junk",
    ]
    loaded = AppMetadata.get_from_json_string(json.dumps(payload))
    assert isinstance(loaded, AppMetadata)
    assert loaded.images == (IMAGE,)
    payload["images"] = "not a list"
    loaded = AppMetadata.get_from_json_string(json.dumps(payload))
    assert isinstance(loaded, AppMetadata) and loaded.images == ()


IMAGE_UUID = UUID("9d15d235-e421-4bcf-aeda-db1bf46ce596").bytes


def test_mp4_image_box_round_trip_and_replace_previous(tmp_path: Path) -> None:
    # Verify the wire format independently of the Python image reader, then
    # exercise keeping, replacing and explicitly clearing existing images.
    dest = tmp_path / "book.abr.m4a"
    jpg, png = image_bytes(), image_bytes("PNG")
    blobs = [AbrImageBlob("img-0001", "image/jpeg", jpg), AbrImageBlob("img-ö", "image/png", png)]
    assert AppMetadata.save_to_mp4(make_meta((IMAGE,)), str(DEMO_M4A), str(dest), image_blobs=blobs) == ""

    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-0001", jpg), ("img-ö", png)]
    data = dest.read_bytes()
    start = data.index(IMAGE_UUID) - 8
    size, kind, image_uuid, layout, index_size = struct.unpack_from(">I4s16sII", data, start)
    assert (size, kind, image_uuid, layout) == (len(data) - start, b"uuid", IMAGE_UUID, 1)
    assert data.find(b"audiobook-data") < data.find(b"mdat") < start
    index_start = start + 32
    index = json.loads(data[index_start:index_start + index_size].decode("utf-8"))
    assert index == [["img-0001", 0, len(jpg)], ["img-ö", len(jpg), len(png)]]
    assert data[index_start + index_size:] == jpg + png
    tags = MP4(dest).tags
    assert tags is not None and not any(key.startswith(f"----:{APP_META_MP4_MEAN}:img-") for key in tags)
    loaded = AppMetadata.load_from_file(str(dest))
    assert loaded is not None and loaded.images == (IMAGE,) and loaded.version == ABR_VERSION == 6

    assert AppMetadata.save_to_mp4(make_meta((IMAGE,)), str(dest)) == ""
    assert dest.read_bytes().endswith(data[start:])
    assert AppMetadata.save_to_mp4(make_meta(), str(dest), image_blobs=[blobs[1]]) == ""
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-ö", png)]
    assert dest.read_bytes().count(IMAGE_UUID) == 1
    assert AppMetadata.save_to_mp4(make_meta(), str(dest), image_blobs=[]) == ""
    assert IMAGE_UUID not in dest.read_bytes()


def test_mp4_legacy_images_migrate_without_affecting_other_tags(tmp_path: Path) -> None:
    dest = tmp_path / "book.m4a"
    dest.write_bytes(DEMO_M4A.read_bytes())
    legacy = f"----:{APP_META_MP4_MEAN}:img-0001"
    ordinary = "----:com.example:img-not-an-abr-image"
    mp4 = MP4(dest)
    mp4[legacy] = MP4FreeForm(b"abc")
    mp4[ordinary] = MP4FreeForm(b"tag")
    mp4.save()
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-0001", b"abc")]

    assert AppMetadata.save_to_mp4(make_meta((IMAGE,)), str(dest)) == ""
    tags = MP4(dest).tags
    assert tags is not None and legacy not in tags and tags[ordinary] == [b"tag"]
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-0001", b"abc")]
    assert IMAGE_UUID in dest.read_bytes()


def test_mp4_extended_image_box_can_be_replaced_without_touching_foreign_uuid(tmp_path: Path) -> None:
    # Use a small extended-size box to exercise the parser and replacement
    # without allocating multigigabyte fixtures. The writer uses the same
    # large-size header when the normal 32-bit size field overflows.
    from tts_audiobook_tool.sound.abr_mp4_images import _uuid_header

    assert _uuid_header(0xFFFFFFFF - 24) == struct.pack(">I4s16s", 0xFFFFFFFF, b"uuid", IMAGE_UUID)
    assert _uuid_header(0x100000000 - 24) == struct.pack(">I4sQ16s", 1, b"uuid", 0x100000008, IMAGE_UUID)
    dest = tmp_path / "book.m4a"
    other = struct.pack(">I4s16s", 24, b"uuid", bytes(range(16)))
    index = b'[["img-old",0,3]]'
    payload = struct.pack(">II", 1, len(index)) + index + b"abc"
    header = struct.pack(">I4sQ16s", 1, b"uuid", 32 + len(payload), IMAGE_UUID)
    dest.write_bytes(DEMO_M4A.read_bytes() + other + header + payload)
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-old", b"abc")]
    assert AppMetadata.save_to_mp4(
        make_meta(), str(dest), image_blobs=[AbrImageBlob("img-new", "image/jpeg", b"xyz")],
    ) == ""
    assert other in dest.read_bytes() and b"img-old" not in dest.read_bytes()
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-new", b"xyz")]


@pytest.mark.parametrize(("footer", "error_text"), [
    (struct.pack(">I4s", 0, b"free"), "size-zero"),
    (struct.pack(">I4s", 9, b"free"), "Invalid top-level"),
    (struct.pack(">I4s16sI4s", 24, b"uuid", IMAGE_UUID, 8, b"free"), "must be the last"),
])
def test_unsafe_mp4_layout_keeps_existing_file(tmp_path: Path, footer: bytes, error_text: str) -> None:
    # Appending to an EOF-sized box or truncating a nontrailing UUID could
    # corrupt unrelated audio or metadata. A failed edit leaves no staging file.
    dest = tmp_path / "book.m4a"
    original = DEMO_M4A.read_bytes() + footer
    dest.write_bytes(original)
    error = AppMetadata.save_to_mp4(
        make_meta(), str(dest), image_blobs=[AbrImageBlob("img-new", "image/jpeg", b"abc")],
    )
    assert error_text in error
    assert dest.read_bytes() == original
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize(("image_id", "data", "error_text"), [
    ("ü" * (1 << 19), b"abc", "exceeds 1 MiB"),
    ("img-empty", b"", "is empty"),
], ids=["oversized-index", "empty-image"])
def test_invalid_mp4_image_index_leaves_destination_untouched(
    tmp_path: Path, image_id: str, data: bytes, error_text: str,
) -> None:
    # An index that the reader cannot accept must not replace an existing destination.
    dest = tmp_path / "book.m4a"
    dest.write_bytes(b"existing")
    error = AppMetadata.save_to_mp4(make_meta(), str(DEMO_M4A), str(dest), image_blobs=[
        AbrImageBlob(image_id, "image/jpeg", data),
    ])
    assert error_text in error
    assert dest.read_bytes() == b"existing"


def test_flac_image_application_blocks_round_trip(tmp_path: Path) -> None:
    # FLAC stores each image in its own APPLICATION block (16 MiB limit per block)
    path = tmp_path / "book.abr.flac"
    sf.write(str(path), np.zeros(8000, dtype="float32"), 8000)
    jpg = image_bytes()
    assert AppMetadata.save_to_flac(make_meta((IMAGE,)), str(path), image_blobs=[AbrImageBlob("img-0001", "image/jpeg", jpg)]) == ""
    assert AudioMetaUtil.get_flac_images(str(path)) == [("img-0001", jpg)]
    loaded = AppMetadata.load_from_file(str(path))
    assert loaded is not None and loaded.images == (IMAGE,)
    assert AppMetadata.save_to_flac(make_meta(), str(path), image_blobs=[]) == ""
    assert AudioMetaUtil.get_flac_images(str(path)) == []


def test_guess_image_mime() -> None:
    assert AudioMetaUtil.guess_image_mime(image_bytes()) == "image/jpeg"
    assert AudioMetaUtil.guess_image_mime(image_bytes("PNG")) == "image/png"
    assert AudioMetaUtil.guess_image_mime(b"nope") == ""


def group(images_before: list[str] | None = None, images_after: list[str] | None = None) -> PhraseGroup:
    return PhraseGroup([Phrase("x.", Reason.PARAGRAPH)], images_before=images_before, images_after=images_after)


def test_make_abr_images_maps_groups_to_leaves_and_deduplicates_blobs(tmp_path: Path) -> None:
    # "before" uses the group's first leaf and "after" its last leaf (group 1
    # is subdivided into leaves 1-3); a shared file is embedded once across
    # the full book, and missing files are reported.
    (tmp_path / "img-0001.jpg").write_bytes(image_bytes(size=(300, 400)))
    (tmp_path / "img-0002.png").write_bytes(image_bytes("PNG", size=(500, 200)))
    groups = [
        group(images_before=["img-0001.jpg"]),
        group(images_after=["img-0002.png", "img-0001.jpg"]),
        group(images_before=["missing.jpg"]),
        group(images_after=["img-0002.png"]),
    ]
    start_indices = [0, 1, 4, 5]

    result = make_abr_images(groups, str(tmp_path), start_indices, text_segment_count=6)

    assert [(image.id, image.leaf_index, image.position, image.mime, image.width, image.height) for image in result.overlay] == [
        ("img-0001", 0, "before", "image/jpeg", 300, 400),
        ("img-0002", 3, "after", "image/png", 500, 200),
        ("img-0001", 3, "after", "image/jpeg", 300, 400),
        ("img-0002", 5, "after", "image/png", 500, 200),
    ]
    assert [blob.id for blob in result.blobs] == ["img-0001", "img-0002"]
    assert result.missing_file_names == ["missing.jpg"]
    assert all(image.page is None for image in result.overlay)


def test_make_abr_images_carries_image_page_ordinals(tmp_path: Path) -> None:
    # Images of image pages carry their page ordinal; images among the text
    # carry none. A missing file leaves a gap in the ordinals, which only group.
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        (tmp_path / name).write_bytes(image_bytes())
    groups = [
        PhraseGroup(
            [Phrase("x.", Reason.PARAGRAPH)],
            images_before=["a.jpg", "missing.jpg", "b.jpg", "c.jpg", "d.jpg"],
            images_before_pages=[1, 2, 3, 3, 0],
        ),
    ]

    result = make_abr_images(groups, str(tmp_path), [0], text_segment_count=1)

    assert [(image.id, image.page) for image in result.overlay] == [
        ("img-a", 1), ("img-b", 3), ("img-c", 3), ("img-d", None),
    ]


def test_overlay_page_round_trips_and_malformed_page_keeps_the_image() -> None:
    # `page` is written only when set; a malformed value loads as None rather
    # than dropping the entry (the image then shows among the text)
    paged = IMAGE._replace(page=2)
    assert "page" not in IMAGE.to_dict() and paged.to_dict()["page"] == 2
    payload = json.loads(make_meta((paged,)).to_json_string())
    loaded = AppMetadata.get_from_json_string(json.dumps(payload))
    assert isinstance(loaded, AppMetadata) and loaded.images == (paged,)
    for bad in (0, -1, 1.5, "2", True, None):
        payload["images"][0]["page"] = bad
        loaded = AppMetadata.get_from_json_string(json.dumps(payload))
        assert isinstance(loaded, AppMetadata) and loaded.images == (IMAGE,)


def rgba_png_bytes(size: tuple[int, int], alpha: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", size, (10, 20, 30, alpha)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("preset", [EpubImageSize.MEDIUM, EpubImageSize.SMALL])
def test_abr_image_preset_resizes_and_describes_embedded_webp(tmp_path: Path, preset: EpubImageSize) -> None:
    # The overlay describes the resized WebP, not the original PNG on disk.
    path = tmp_path / "img-0001.png"
    original = image_bytes("PNG", (1600, 2400))
    path.write_bytes(original)
    sizes = make_abr_images([group([path.name])], str(tmp_path), [0], 1, preset)
    (blob,), (entry,) = sizes.blobs, sizes.overlay
    with Image.open(io.BytesIO(blob.data)) as embedded:
        assert embedded.format == "WEBP"
        assert embedded.size == (entry.width, entry.height)
    assert blob.mime == entry.mime == "image/webp"
    assert 0.99 * preset.max_pixels <= entry.width * entry.height <= preset.max_pixels
    assert entry.width / entry.height == pytest.approx(2 / 3, abs=0.002)
    assert path.read_bytes() == original


def test_small_preset_keeps_transparency_only_where_pixels_use_it(tmp_path: Path) -> None:
    # An RGBA PNG is resized like any other image. Its alpha survives only if
    # some pixel is actually transparent; a fully opaque one is stored as RGB.
    (tmp_path / "img-0001.png").write_bytes(rgba_png_bytes((1100, 1100), 128))
    (tmp_path / "img-0002.png").write_bytes(rgba_png_bytes((1100, 1100), 255))

    sizes = make_abr_images([group(["img-0001.png", "img-0002.png"])], str(tmp_path), [0], 1, EpubImageSize.SMALL)

    modes = []
    for blob, entry in zip(sizes.blobs, sizes.overlay, strict=True):
        assert blob.mime == entry.mime == "image/webp"
        assert entry.width * entry.height <= EpubImageSize.SMALL.max_pixels
        with Image.open(io.BytesIO(blob.data)) as embedded:
            modes.append(embedded.mode)
            if embedded.mode == "RGBA":
                assert embedded.getchannel("A").getextrema() == (128, 128)
    assert modes == ["RGBA", "RGB"]


def test_small_preset_keeps_animation_and_smaller_originals(tmp_path: Path) -> None:
    # Neither a WebP larger than an already-small source nor flattening an animation is useful.
    animation = io.BytesIO()
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    frames[0].save(animation, format="GIF", save_all=True, append_images=frames[1:])
    # Noise saved at a very low quality: re-encoding at the preset quality grows it
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    compact = io.BytesIO()
    noise.save(compact, format="WEBP", quality=5)
    sources = {
        "img-animated.gif": animation.getvalue(),
        "img-compact.webp": compact.getvalue(),
    }
    for name, data in sources.items():
        (tmp_path / name).write_bytes(data)

    sizes = make_abr_images([group(list(sources))], str(tmp_path), [0], 1, EpubImageSize.SMALL)

    assert [blob.data for blob in sizes.blobs] == list(sources.values())
    assert [entry.mime for entry in sizes.overlay] == ["image/gif", "image/webp"]


def test_shared_cache_prepares_each_image_once_across_output_files(tmp_path: Path, monkeypatch) -> None:
    # Every output file of a split export embeds the full book's images. With
    # one cache for the export, each file is read and re-encoded once, while
    # each output file still gets its full overlay, blobs and missing report.
    from tts_audiobook_tool.project_support import abr_images_util

    prepared: list[str] = []
    real_prepare_file = abr_images_util._prepare_file

    def counting_prepare_file(path: str, image_size: EpubImageSize):
        prepared.append(Path(path).name)
        return real_prepare_file(path, image_size)

    monkeypatch.setattr(abr_images_util, "_prepare_file", counting_prepare_file)
    (tmp_path / "img-0001.png").write_bytes(image_bytes("PNG", (1600, 2400)))
    groups = [group(["img-0001.png", "missing.jpg"]), group(images_after=["img-0001.png"])]
    cache = abr_images_util.AbrImageCache()

    parts = [
        make_abr_images(groups, str(tmp_path), [0, 1], 2, EpubImageSize.SMALL, cache=cache)
        for _ in range(3)
    ]

    assert sorted(prepared) == ["img-0001.png", "missing.jpg"]
    for part in parts:
        assert part == parts[0]
        assert [blob.id for blob in part.blobs] == ["img-0001"]
        assert len(part.overlay) == 2
        assert part.missing_file_names == ["missing.jpg"]


@pytest.mark.parametrize("preset", [EpubImageSize.ORIGINAL, EpubImageSize.SMALL])
def test_overlay_dimensions_follow_exif_rotation(tmp_path: Path, preset: EpubImageSize) -> None:
    # Browsers display an EXIF-rotated JPEG rotated, so the overlay's reserved
    # size must be the rotated one: whether the original bytes are embedded or
    # a re-encoded (already rotated) WebP
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise
    buffer = io.BytesIO()
    Image.new("RGB", (1600, 1200), (10, 20, 30)).save(buffer, format="JPEG", exif=exif)
    (tmp_path / "img-0001.jpg").write_bytes(buffer.getvalue())

    sizes = make_abr_images([group(["img-0001.jpg"])], str(tmp_path), [0], 1, preset)

    (blob,), (entry,) = sizes.blobs, sizes.overlay
    assert entry.width < entry.height
    assert entry.width / entry.height == pytest.approx(3 / 4, abs=0.002)
    with Image.open(io.BytesIO(blob.data)) as embedded:
        if embedded.format == "WEBP":
            assert embedded.size == (entry.width, entry.height)
        else:
            assert embedded.size == (entry.height, entry.width)


def test_reduced_size_preset_skips_images_without_webp_support(tmp_path: Path, monkeypatch) -> None:
    # Without WebP encoding, the reduced-size presets can't produce their
    # output, so still images are left out and reported (the export warns);
    # the Original preset doesn't encode and is unaffected
    from tts_audiobook_tool.project_support import abr_images_util

    monkeypatch.setattr(abr_images_util, "has_webp_support", lambda: False)
    (tmp_path / "img-0001.png").write_bytes(image_bytes("PNG", (1600, 2400)))
    groups = [group(["img-0001.png"])]

    skipped = make_abr_images(groups, str(tmp_path), [0], 1, EpubImageSize.MEDIUM)
    original = make_abr_images(groups, str(tmp_path), [0], 1, EpubImageSize.ORIGINAL)

    assert (skipped.overlay, skipped.blobs, skipped.no_webp_file_names) == ((), [], ["img-0001.png"])
    assert skipped.missing_file_names == []
    assert len(original.blobs) == 1 and original.no_webp_file_names == []
