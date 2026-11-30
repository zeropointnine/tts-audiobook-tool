"""
Builds the ABR `images` overlay and image blobs for an export from the
phrase groups' display image references (PhraseGroup.images_before /
images_after). See plans/epub-images-in-browser-player.md and
docs-dev/abr-metadata-spec.md
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass, field
from typing import cast

from PIL import Image, ImageOps

from tts_audiobook_tool.app_types import EpubImageSize
from tts_audiobook_tool.app_types.app_metadata import AbrImageBlob, AppMetadataImage
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.sound.audio_meta_util import ABR_IMAGE_ID_PREFIX
from tts_audiobook_tool.text_ops.epub_images import ImageInfo, read_image_info


def has_webp_support() -> bool:
    """Whether this Pillow build can encode WebP (the reduced-size presets need it)."""
    from PIL import features
    return bool(features.check("webp"))


def _to_webp_mode(image: Image.Image) -> Image.Image:
    """RGBA when the image has any transparent pixel, else RGB (the modes WebP stores)."""
    if image.has_transparency_data:
        # A mode that can hold alpha says nothing about whether any pixel uses it
        rgba = image.convert("RGBA")
        # A single channel's extrema is (min, max)
        alpha_min = cast(tuple[int, int], rgba.getchannel("A").getextrema())[0]
        return rgba if alpha_min < 255 else rgba.convert("RGB")
    return image if image.mode == "RGB" else image.convert("RGB")


def _prepare_image(data: bytes, info: ImageInfo, preset: EpubImageSize) -> tuple[bytes, ImageInfo] | None:
    """
    The bytes to embed for `preset`, and their description. The reduced-size
    presets re-encode still images as WebP, which keeps transparency; the
    original is kept when re-encoding an image that needs no resizing would
    not make it smaller. Returns None when WebP is needed but unavailable.
    """
    if preset is EpubImageSize.ORIGINAL:
        return data, info

    try:
        with Image.open(io.BytesIO(data)) as source:
            if getattr(source, "is_animated", False):
                return data, info
            if not has_webp_support():
                return None

            # A CMYK profile does not describe the RGB conversion
            icc_profile = source.info.get("icc_profile") if source.mode != "CMYK" else None
            # Bake in EXIF orientation, since the WebP carries no EXIF
            ImageOps.exif_transpose(source, in_place=True)
            image = _to_webp_mode(source)
            width, height = image.size
            needs_resize = width * height > preset.max_pixels
            if needs_resize:
                scale = math.sqrt(preset.max_pixels / (width * height))
                width = max(1, int(width * scale))
                height = max(1, min(int(height * scale), preset.max_pixels // width))
                image = image.resize((width, height), Image.Resampling.LANCZOS)

            output = io.BytesIO()
            if icc_profile:
                image.save(output, format="WEBP", quality=preset.webp_quality, method=4, icc_profile=icc_profile)
            else:
                image.save(output, format="WEBP", quality=preset.webp_quality, method=4)
    except (OSError, ValueError, SyntaxError):
        return data, info

    if not needs_resize and output.tell() >= len(data):
        return data, info
    return output.getvalue(), ImageInfo("image/webp", width, height)


@dataclass
class AbrImages:
    overlay: tuple[AppMetadataImage, ...] = ()
    blobs: list[AbrImageBlob] = field(default_factory=list)
    # File names that are referenced but missing or unreadable
    missing_file_names: list[str] = field(default_factory=list)
    # File names left out because the image size preset needs WebP encoding,
    # which this Pillow build lacks
    no_webp_file_names: list[str] = field(default_factory=list)


def make_abr_images(
        phrase_groups: list[PhraseGroup],
        images_dir: str,
        phrase_to_text_segment_start_indices: list[int],
        text_segment_count: int,
        image_size: EpubImageSize = EpubImageSize.ORIGINAL,
) -> AbrImages:
    """
    Images cover the full book text, including groups without playable audio
    in this output file.

    "before" anchors to the group's first text-segment leaf, "after" to its
    last leaf, so an image never falls inside a subdivided group.
    """
    result = AbrImages()
    overlay: list[AppMetadataImage] = []
    blob_ids: set[str] = set()
    infos: dict[str, tuple[str, str, int, int] | None] = {}

    def load(file_name: str) -> tuple[str, str, int, int] | None:
        if file_name not in infos:
            infos[file_name] = None
            path = os.path.join(images_dir, file_name)
            try:
                with open(path, "rb") as file:
                    data = file.read()
            except OSError:
                data = None
            info = read_image_info(data) if data is not None else None
            prepared = _prepare_image(data, info, image_size) if data is not None and info is not None else None
            if data is None or info is None:
                result.missing_file_names.append(file_name)
            elif prepared is None:
                result.no_webp_file_names.append(file_name)
            else:
                data, info = prepared
                image_id = os.path.splitext(file_name)[0]
                if not image_id.startswith(ABR_IMAGE_ID_PREFIX):
                    image_id = ABR_IMAGE_ID_PREFIX + image_id
                infos[file_name] = (image_id, info.media_type, info.width, info.height)
                if image_id not in blob_ids:
                    blob_ids.add(image_id)
                    result.blobs.append(AbrImageBlob(image_id, info.media_type, data))
        return infos[file_name]

    for group_index, group in enumerate(phrase_groups):
        if not group.images_before and not group.images_after:
            continue
        first_leaf = phrase_to_text_segment_start_indices[group_index]
        if group_index + 1 < len(phrase_to_text_segment_start_indices):
            last_leaf = phrase_to_text_segment_start_indices[group_index + 1] - 1
        else:
            last_leaf = text_segment_count - 1
        for position, file_names, leaf_index in (
            ("before", group.images_before, first_leaf),
            ("after", group.images_after, last_leaf),
        ):
            for file_name in file_names:
                loaded = load(file_name)
                if loaded is None:
                    continue
                image_id, mime, width, height = loaded
                overlay.append(AppMetadataImage(
                    id=image_id,
                    leaf_index=leaf_index,
                    position=position,  # type: ignore[arg-type]
                    mime=mime,
                    width=width,
                    height=height,
                ))
    result.overlay = tuple(overlay)
    return result
