import json
from pathlib import Path
import shutil
import tempfile
from typing import Sequence, cast

import mutagen.mp4
from mutagen.mp4 import MP4, MP4Tags, MP4FreeForm, AtomDataType
from mutagen.flac import FLAC, FLACNoHeaderError, FLACVorbisError, MetadataBlock

from tts_audiobook_tool.constants import *
from tts_audiobook_tool.l import L
from tts_audiobook_tool.sound.abr_mp4_images import make_image_box_prefix, read_images, scan_top_level
from tts_audiobook_tool.util import *

# ABR image storage (see docs-dev/abr-metadata-spec.md, "images"):
# - FLAC: APPLICATION metadata block = application id + UTF-8 image id + NUL + image bytes
# - MP4: trailing UUID box; v5 used freeform tags `----:<APP_META_MP4_MEAN>:<image id>`
FLAC_APPLICATION_BLOCK_CODE = 2
FLAC_ABR_IMAGE_APPLICATION_ID = b"TTSA"
# 24-bit FLAC metadata block length
FLAC_MAX_BLOCK_SIZE = (1 << 24) - 1
ABR_IMAGE_ID_PREFIX = "img-"
_LEGACY_MP4_IMAGE_PREFIX = f"----:{APP_META_MP4_MEAN}:{ABR_IMAGE_ID_PREFIX}"


class AudioMetaUtil:

    @staticmethod
    def get_flac_metadata_field(path: str, field_name: str) -> str:

        # Normalize field name to uppercase (FLAC standard)
        field_name = field_name.upper()

        try:
            flac = FLAC(path)
        except Exception:
            return ""
        if not flac.tags:
            return ""
        result = flac[field_name][0] if field_name in flac else ""
        return result


    # TODO: add optional dest file path, matching mp4 version
    @staticmethod
    def set_flac_custom_metadata_field(
            src_path: str,
            field_name: str,
            value: str,
            dest_path: str = "",
            images: list[tuple[str, bytes]] | None = None,
    ) -> str:
        """
        Adds string metadata to pre-existing or copied FLAC file.
        `images` (id, bytes), when not None, replaces the ABR image blocks.
        Returns error message on fail
        """

        # Normalize field name to uppercase (FLAC standard)
        field_name = field_name.upper()

        file_to_modify = dest_path if dest_path else src_path
        if dest_path and src_path != dest_path:
            try:
                shutil.copy2(src_path, dest_path)
            except Exception as e:
                return make_error_string(e)
        try:
            flac = FLAC(file_to_modify)

            if field_name in flac:
                del flac[field_name]

            # Mutagen requires list even for single values
            flac[field_name] = [value]

            if images is not None:
                flac.metadata_blocks = [
                    block for block in flac.metadata_blocks
                    if not AudioMetaUtil._is_flac_abr_image_block(block)
                ]
                for image_id, data in images:
                    content = FLAC_ABR_IMAGE_APPLICATION_ID + image_id.encode("utf-8") + b"\x00" + data
                    if len(content) > FLAC_MAX_BLOCK_SIZE:
                        L.w(f"Image {image_id} exceeds the FLAC metadata block size limit; skipped")
                        continue
                    block = MetadataBlock(content)
                    block.code = FLAC_APPLICATION_BLOCK_CODE  # type: ignore[attr-defined]
                    flac.metadata_blocks.append(block)

            # Save changes
            flac.save()

        except (FLACNoHeaderError, FLACVorbisError, IOError, Exception) as e:
            return make_error_string(e)

        return "" # success


    @staticmethod
    def _is_flac_abr_image_block(block: object) -> bool:
        return (
            getattr(block, "code", None) == FLAC_APPLICATION_BLOCK_CODE
            and isinstance(getattr(block, "data", None), bytes)
            and block.data.startswith(FLAC_ABR_IMAGE_APPLICATION_ID)  # type: ignore[attr-defined]
        )

    @staticmethod
    def guess_image_mime(data: bytes) -> str:
        """Image media type from magic bytes ("" when unknown)."""
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        return ""

    @staticmethod
    def get_flac_images(path: str) -> list[tuple[str, bytes]]:
        """The ABR image blocks of a FLAC file as (id, bytes); empty on error."""
        try:
            flac = FLAC(path)
        except Exception:
            return []
        result: list[tuple[str, bytes]] = []
        for block in flac.metadata_blocks:
            if not AudioMetaUtil._is_flac_abr_image_block(block):
                continue
            content = block.data[len(FLAC_ABR_IMAGE_APPLICATION_ID):]
            separator = content.find(b"\x00")
            if separator <= 0:
                continue
            try:
                image_id = content[:separator].decode("utf-8")
            except UnicodeDecodeError:
                continue
            result.append((image_id, content[separator + 1:]))
        return result

    @staticmethod
    def get_mp4_images(path: str, mean: str) -> list[tuple[str, bytes]]:
        """ABR images as (id, bytes); falls back to v5 tags, or empty on error."""
        try:
            if mean == APP_META_MP4_MEAN:
                with open(path, "rb") as file:
                    box = scan_top_level(file).image_box
                    if box is not None:
                        return read_images(file, box)
            return AudioMetaUtil._legacy_mp4_images(MP4(path).tags, mean)
        except Exception:
            return []

    @staticmethod
    def _legacy_mp4_images(tags: MP4Tags | None, mean: str) -> list[tuple[str, bytes]]:
        if tags is None:
            return []
        namespace = f"----:{mean}:"
        prefix = namespace + ABR_IMAGE_ID_PREFIX
        return [(key[len(namespace):], bytes(values[0])) for key, values in tags.items()
                if key.startswith(prefix) and values]

    @staticmethod
    def get_mp4_metadata_tag(mp4_path: str, mean: str, tag: str) -> tuple[str, str]:
        """
        Returns content and error message, mutually exclusive
        """

        tag_key = f"----:{mean}:{tag}"

        try:
            audio = MP4(mp4_path)
            if audio.tags is None or tag_key not in audio.tags:
                return "", f"Tag '{tag_key}' not found in {mp4_path}"

            freeform_tag_list = audio.tags[tag_key]
            if not freeform_tag_list:
                return "", f"Tag '{tag_key}' is empty in {mp4_path}"

            utf8_bytes = freeform_tag_list[0]
            string = str(utf8_bytes, encoding='utf-8')
        except (FileNotFoundError, KeyError, UnicodeDecodeError, Exception) as e:
            return "", make_error_string(e)

        return string, ""

    @staticmethod
    def set_mp4_metadata_tag(
            src_path: str,
            mean: str,
            tag: str,
            value: str,
            dest_path: str = "",
    ) -> str:
        """Adds a raw UTF-8 freeform tag to an existing or copied MP4."""
        try:
            utf8_bytes = value.encode("utf-8")
            file_to_modify = dest_path or src_path
            if dest_path and src_path != dest_path:
                shutil.copy2(src_path, dest_path)
            mp4 = MP4(file_to_modify)
            AudioMetaUtil._set_mp4_freeform(mp4, mean, tag, utf8_bytes)
            mp4.save(file_to_modify)
        except mutagen.mp4.MP4StreamInfoError as e:
            return f"Couldn't open mp4 file with mutagen: {e}"
        except FileNotFoundError:
            return f"File not found: {src_path}"
        except Exception as e:
            return make_error_string(e)
        return ""

    @staticmethod
    def _set_mp4_freeform(mp4: MP4, mean: str, tag: str, value: bytes) -> None:
        if mp4.tags is None:
            mp4.add_tags()
        tags = cast(MP4Tags, mp4.tags)
        tags[f"----:{mean}:{tag}"] = MP4FreeForm(value, dataformat=AtomDataType.UTF8)

    @staticmethod
    def set_mp4_abr_metadata(
            src_path: str,
            value: str,
            dest_path: str = "",
            images: Sequence[tuple[str, bytes]] | None = None,
    ) -> str:
        """Write ABR metadata and replace images, or preserve them when omitted."""
        stage: Path | None = None
        try:
            payload = json.loads(value)
            if not isinstance(payload, dict):
                raise ValueError("ABR metadata must be a JSON object")
            version = payload.get("version", 1)
            if type(version) is not int or version < 1:
                raise ValueError("Invalid ABR metadata version")
            if version < ABR_VERSION:
                payload["version"] = ABR_VERSION
                value = json.dumps(payload)
            utf8_bytes = value.encode("utf-8")
            prefix = make_image_box_prefix(images) if images else b""

            # Stage the entire edit, so failure cannot lose the old tags or
            # image box (especially when updating an existing file in place).
            target = Path(dest_path or src_path).resolve()
            fd, stage_name = tempfile.mkstemp(dir=target.parent, prefix=".abr-", suffix=".mp4")
            stage = Path(stage_name)
            os.close(fd)
            shutil.copy2(src_path, stage)
            with stage.open("r+b") as file:
                layout = scan_top_level(file)
                if images is not None and layout.image_box is not None:
                    file.truncate(layout.image_box.start)

            mp4 = MP4(stage)
            if images is None and layout.image_box is None:
                images = AudioMetaUtil._legacy_mp4_images(mp4.tags, APP_META_MP4_MEAN)
                if images:
                    prefix = make_image_box_prefix(images)
            if mp4.tags is not None:
                for key in list(mp4.tags):
                    if key.startswith(_LEGACY_MP4_IMAGE_PREFIX):
                        del mp4.tags[key]
            AudioMetaUtil._set_mp4_freeform(mp4, APP_META_MP4_MEAN, APP_META_MP4_TAG, utf8_bytes)
            mp4.save(stage)

            if images:
                with stage.open("r+b") as file:
                    layout = scan_top_level(file)
                    if layout.ends_with_size_zero:
                        raise ValueError("Cannot append ABR images after a size-zero MP4 box")
                    if layout.image_box is not None:
                        raise ValueError("Cannot append a duplicate ABR image box")
                    file.seek(layout.eof)
                    file.write(prefix)
                    for _, data in images:
                        file.write(data)
            os.replace(stage, target)
        except Exception as e:
            return make_error_string(e)
        finally:
            if stage is not None:
                try:
                    stage.unlink(missing_ok=True)
                except OSError:
                    pass
        return ""

    @staticmethod
    def get_audio_duration(path: str) -> float | None:
        """
        Returns the duration in seconds of a FLAC or MP4 file, or None
        """
        suffix = Path(path).suffix.lower()
        if suffix == ".flac":
            try:
                flac = FLAC(path)
            except Exception as e:
                L.e(f"{e}")
                return None
            if flac.info:
                return flac.info.length
            else:
                return None
        elif suffix in AAC_SUFFIXES:
            try:
                mp4 = MP4(path)
            except Exception as e:
                L.e(f"{e}")
                return None
            if mp4.info:
                return mp4.info.length
            else:
                return None
        else:
            return None
