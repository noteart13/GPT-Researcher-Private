import os
import urllib.parse
import zipfile
from pathlib import Path

import pytest

from backend import utils


TINY_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def test_prepare_markdown_images_for_docx_writes_data_images_to_local_assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("outputs", exist_ok=True)

    markdown = f"# Report\n\n![Tiny image]({TINY_PNG})"
    processed = utils._prepare_markdown_images_for_export(markdown, "sample", "docx")

    assert "data:image" not in processed
    assert "Tiny image" in processed
    assert "outputs/export_assets" in processed

    image_path = processed.split("](", 1)[1].split(")", 1)[0]
    assert os.path.exists(image_path)


def test_prepare_markdown_images_reuses_cached_remote_assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("outputs/export_assets", exist_ok=True)

    url = "https://example.com/research-image.png"
    cached_path = utils._asset_path_for_image(url, "sample", ".png")
    with open(cached_path, "wb") as image_file:
        image_file.write(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02"
            b"\x00\x00\x00\x0bIDATx\xdac\xfc\xff\x1f\x00\x03\x03"
            b"\x02\x00\xef\xbf\xa7\xdb\x00\x00\x00\x00IEND\xaeB`\x82"
        )

    markdown = f"# Report\n\n![Cached image]({url})"
    processed = utils._prepare_markdown_images_for_export(markdown, "sample", "docx")

    assert "https://example.com" not in processed
    assert "Image unavailable" not in processed
    assert Path(cached_path).as_posix() in processed


@pytest.mark.asyncio
async def test_write_text_to_md_preserves_image_markdown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("outputs", exist_ok=True)

    markdown = "# Report\n\n![Remote](https://example.com/image.png)"
    encoded_path = await utils.write_text_to_md(markdown, "sample")

    path = urllib.parse.unquote(encoded_path)
    with open(path, encoding="utf-8") as md_file:
        assert md_file.read() == markdown


@pytest.mark.asyncio
async def test_write_md_to_word_embeds_localized_data_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("outputs", exist_ok=True)

    encoded_path = await utils.write_md_to_word(f"# Report\n\n![Tiny image]({TINY_PNG})", "sample")

    path = urllib.parse.unquote(encoded_path)
    assert os.path.exists(path)
    with zipfile.ZipFile(path) as docx:
        media_files = [name for name in docx.namelist() if name.startswith("word/media/")]

    assert media_files
