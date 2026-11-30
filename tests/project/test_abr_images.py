"""ABR display images: JSON overlay, container storage (MP4 atoms / FLAC blocks) and export building."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from tts_audiobook_tool.app_types import EpubImageSize
from tts_audiobook_tool.app_types.app_metadata import AbrImageBlob, AppMetadata, AppMetadataImage
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import APP_META_MP4_MEAN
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


def test_mp4_image_atoms_round_trip_and_replace_previous(tmp_path: Path) -> None:
    # Image atoms sit in moov (before mdat, with the text tag) and a re-save
    # replaces rather than accumulates them. Atom order among freeform tags is
    # mutagen's (by value size), so it is not asserted.
    dest = tmp_path / "book.abr.m4a"
    jpg, png = image_bytes(), image_bytes("PNG")
    blobs = [AbrImageBlob("img-0001", "image/jpeg", jpg), AbrImageBlob("img-0002", "image/png", png)]
    assert AppMetadata.save_to_mp4(make_meta((IMAGE,)), str(DEMO_M4A), str(dest), image_blobs=blobs) == ""

    assert sorted(AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN)) == [("img-0001", jpg), ("img-0002", png)]
    data = dest.read_bytes()
    assert data.find(b"audiobook-data") < data.find(b"mdat") and data.find(b"img-0001") < data.find(b"mdat")
    loaded = AppMetadata.load_from_file(str(dest))
    assert loaded is not None and loaded.images == (IMAGE,)

    assert AppMetadata.save_to_mp4(make_meta(), str(dest), image_blobs=[blobs[1]]) == ""
    assert AudioMetaUtil.get_mp4_images(str(dest), APP_META_MP4_MEAN) == [("img-0002", png)]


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


@pytest.mark.parametrize("preset", [EpubImageSize.MEDIUM, EpubImageSize.SMALL])
def test_abr_image_preset_resizes_and_describes_embedded_jpeg(tmp_path: Path, preset: EpubImageSize) -> None:
    # The overlay describes the resized JPEG, not the original PNG on disk.
    path = tmp_path / "img-0001.png"
    original = image_bytes("PNG", (1600, 2400))
    path.write_bytes(original)
    sizes = make_abr_images([group([path.name])], str(tmp_path), [0], 1, preset)
    (blob,), (entry,) = sizes.blobs, sizes.overlay
    with Image.open(io.BytesIO(blob.data)) as embedded:
        assert embedded.format == "JPEG"
        assert embedded.size == (entry.width, entry.height)
    assert blob.mime == entry.mime == "image/jpeg"
    assert 0.99 * preset.max_pixels <= entry.width * entry.height <= preset.max_pixels
    assert entry.width / entry.height == pytest.approx(2 / 3, abs=0.002)
    assert path.read_bytes() == original


def test_small_preset_keeps_transparency_animation_and_smaller_originals(tmp_path: Path) -> None:
    # Neither a JPEG larger than the source nor a lossy conversion of special images is useful.
    alpha = io.BytesIO()
    Image.new("RGBA", (1100, 1100), (10, 20, 30, 128)).save(alpha, format="PNG")
    animation = io.BytesIO()
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    frames[0].save(animation, format="GIF", save_all=True, append_images=frames[1:])
    sources = {
        "img-alpha.png": alpha.getvalue(),
        "img-animated.gif": animation.getvalue(),
        "img-tiny.png": image_bytes("PNG", (32, 32)),
    }
    for name, data in sources.items():
        (tmp_path / name).write_bytes(data)

    sizes = make_abr_images([group(list(sources))], str(tmp_path), [0], 1, EpubImageSize.SMALL)

    assert [blob.data for blob in sizes.blobs] == list(sources.values())
    assert [entry.mime for entry in sizes.overlay] == ["image/png", "image/gif", "image/png"]
