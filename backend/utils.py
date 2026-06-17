import aiofiles
import urllib
import mistune
import os
import ctypes.util
import re
import base64
import hashlib
from pathlib import Path
from urllib.parse import urlparse

async def write_to_file(filename: str, text: str) -> None:
    """Asynchronously write text to a file in UTF-8 encoding.

    Args:
        filename (str): The filename to write to.
        text (str): The text to write.
    """
    # Ensure text is a string
    if not isinstance(text, str):
        text = str(text)

    # Convert text to UTF-8, replacing any problematic characters
    text_utf8 = text.encode('utf-8', errors='replace').decode('utf-8')

    async with aiofiles.open(filename, "w", encoding='utf-8') as file:
        await file.write(text_utf8)

async def write_text_to_md(text: str, filename: str = "") -> str:
    """Writes text to a Markdown file and returns the file path.

    Args:
        text (str): Text to write to the Markdown file.

    Returns:
        str: The file path of the generated Markdown file.
    """
    file_path = f"outputs/{filename[:60]}.md"
    await write_to_file(file_path, text)
    return urllib.parse.quote(file_path)


_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_EXPORT_ASSET_DIR = os.path.join("outputs", "export_assets")
_DOCX_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp"}


def _strip_unreachable_markdown_images(text: str, remove_remote: bool = False) -> str:
    """Remove remote Markdown images that cannot be fetched for exports."""
    import requests

    def replace_image(match: re.Match) -> str:
        alt_text = match.group(1).strip()
        url = match.group(2).strip()

        if url.startswith(("/outputs/", "outputs/", "data:image/")):
            return match.group(0)

        if not url.startswith(("http://", "https://")):
            return match.group(0)

        if remove_remote:
            return f"\n<!-- Removed remote image from DOCX export: {alt_text or url} -->\n"

        try:
            response = requests.get(url, timeout=6, stream=True, headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            })
            content_type = response.headers.get("content-type", "").lower()
            response.close()
            if response.ok and content_type.startswith("image/"):
                return match.group(0)
        except Exception:
            pass

        return f"\n<!-- Removed unavailable image: {alt_text or url} -->\n"

    return _MARKDOWN_IMAGE_RE.sub(replace_image, text)


def _markdown_image_label(alt_text: str, url: str) -> str:
    return alt_text or os.path.basename(urlparse(url).path) or url


def _image_extension(content_type: str, url: str) -> str:
    content_type = (content_type or "").split(";")[0].strip().lower()
    extension = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/svg+xml": ".svg",
        "image/bmp": ".bmp",
    }.get(content_type)
    if extension:
        return extension

    path_extension = os.path.splitext(urlparse(url).path)[1].lower()
    if path_extension in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".bmp"}:
        return path_extension
    return ".img"


def _asset_path_for_image(url: str, filename: str, extension: str) -> str:
    safe_filename = re.sub(r"[^\w\s-]", "", filename or "report").strip()[:60] or "report"
    digest = hashlib.sha256(url.encode("utf-8", errors="ignore")).hexdigest()[:16]
    os.makedirs(_EXPORT_ASSET_DIR, exist_ok=True)
    return os.path.abspath(os.path.join(_EXPORT_ASSET_DIR, f"{safe_filename}_{digest}{extension}"))


def _find_cached_image_asset(url: str, filename: str) -> str | None:
    safe_filename = re.sub(r"[^\w\s-]", "", filename or "report").strip()[:60] or "report"
    digest = hashlib.sha256(url.encode("utf-8", errors="ignore")).hexdigest()[:16]
    asset_dir = Path(_EXPORT_ASSET_DIR)
    if not asset_dir.exists():
        return None

    for extension in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".img"):
        candidate = asset_dir / f"{safe_filename}_{digest}{extension}"
        if candidate.exists():
            return os.path.abspath(candidate)
    return None


def _local_output_path(url: str) -> str:
    if url.startswith("/outputs/"):
        return os.path.abspath(url.lstrip("/"))
    if url.startswith("outputs/"):
        return os.path.abspath(url)
    return url


def _write_data_image(url: str, filename: str) -> str | None:
    match = re.match(r"data:(image/[^;,]+)(?:;[^,]*)?;base64,(.+)$", url, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None

    extension = _image_extension(match.group(1), "")
    path = _asset_path_for_image(url, filename, extension)
    if os.path.exists(path):
        return path

    try:
        with open(path, "wb") as image_file:
            image_file.write(base64.b64decode(match.group(2), validate=False))
        return path
    except Exception:
        return None


def _download_remote_image(url: str, filename: str) -> str | None:
    import requests

    cached_path = _find_cached_image_asset(url, filename)
    if cached_path:
        return cached_path

    try:
        response = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            },
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if not content_type.lower().startswith("image/"):
            return None

        extension = _image_extension(content_type, url)
        path = _asset_path_for_image(url, filename, extension)
        if not os.path.exists(path):
            with open(path, "wb") as image_file:
                image_file.write(response.content)
        return path
    except Exception:
        return None


def _convert_image_for_docx(path: str) -> str | None:
    extension = os.path.splitext(path)[1].lower()
    if extension in _DOCX_IMAGE_EXTENSIONS:
        return path

    if extension == ".svg":
        try:
            import fitz

            converted_path = f"{os.path.splitext(path)[0]}.png"
            if os.path.exists(converted_path):
                return converted_path

            with fitz.open(path) as svg_doc:
                if len(svg_doc) == 0:
                    return None
                pix = svg_doc[0].get_pixmap(alpha=True)
                pix.save(converted_path)
            return converted_path
        except Exception:
            return None

    try:
        from PIL import Image

        converted_path = f"{os.path.splitext(path)[0]}.png"
        if os.path.exists(converted_path):
            return converted_path

        with Image.open(path) as image:
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGBA")
            image.save(converted_path, "PNG")
        return converted_path
    except Exception:
        return None


def _prepare_markdown_images_for_export(text: str, filename: str, target: str) -> str:
    """Rewrite Markdown image URLs to local files so export converters include them."""
    def replace_image(match: re.Match) -> str:
        alt_text = match.group(1).strip()
        url = match.group(2).strip()
        local_path = None

        if url.startswith("data:image/"):
            local_path = _write_data_image(url, filename)
        elif url.startswith(("http://", "https://")):
            local_path = _download_remote_image(url, filename)
        else:
            candidate = _local_output_path(url)
            if os.path.exists(candidate):
                local_path = os.path.abspath(candidate)

        if target in {"docx", "pymupdf"} and local_path:
            local_path = _convert_image_for_docx(local_path)

        if local_path:
            return f"![{alt_text}]({Path(local_path).as_posix()})"

        if target == "docx":
            label = _markdown_image_label(alt_text, url)
            return f"\n_Image unavailable in DOCX export: {label}_\n"

        return match.group(0)

    return _MARKDOWN_IMAGE_RE.sub(replace_image, text)

def _preprocess_images_for_pdf(text: str) -> str:
    """Convert web image URLs to absolute file paths for PDF generation.
    
    Transforms /outputs/images/... URLs to absolute file:// paths that
    weasyprint can resolve.
    """
    base_path = os.path.abspath(".")
    
    # Pattern to find markdown images with /outputs/ URLs
    def replace_image_url(match):
        alt_text = match.group(1)
        url = match.group(2)
        
        # Convert /outputs/... to absolute path
        if url.startswith("/outputs/"):
            abs_path = os.path.join(base_path, url.lstrip("/"))
            return f"![{alt_text}]({abs_path})"
        return match.group(0)
    
    # Match ![alt text](/outputs/images/...)
    pattern = r'!\[([^\]]*)\]\((/outputs/[^)]+)\)'
    return re.sub(pattern, replace_image_url, text)


def _find_pdf_font() -> str | None:
    """Find a Unicode-capable font for the PyMuPDF fallback renderer."""
    candidates = [
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    return next((path for path in candidates if os.path.exists(path)), None)


def _plain_markdown_line(line: str) -> str:
    line = _MARKDOWN_IMAGE_RE.sub(r"\1", line)
    line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
    line = re.sub(r"[*_`~]+", "", line)
    return line.strip()


def _resolve_markdown_image_url(url: str) -> str:
    return _local_output_path(url)


def _write_md_to_pdf_with_pymupdf(text: str, file_path: str) -> None:
    """Pure-Python PDF fallback for environments where WeasyPrint cannot run."""
    import fitz
    import requests

    doc = fitz.open()
    margin = 54
    page_width, page_height = 595, 842
    content_width = page_width - (margin * 2)
    max_image_height = 330
    y = margin
    fontfile = _find_pdf_font()
    fontname = "gptrfont" if fontfile else "helv"

    def new_page():
        nonlocal y
        page = doc.new_page(width=page_width, height=page_height)
        if fontfile:
            page.insert_font(fontname=fontname, fontfile=fontfile)
        y = margin
        return page

    page = new_page()

    def ensure_space(height: float):
        nonlocal page
        if y + height > page_height - margin:
            page = new_page()

    def write_text(value: str, size: int = 11, color=(0.12, 0.12, 0.12), spacing: int = 8):
        nonlocal y, page
        if not value:
            y += spacing
            return

        line_height = size * 1.45
        height = max(line_height * 2, min(260, (len(value) / 75 + 1) * line_height))
        while True:
            ensure_space(height)
            rect = fitz.Rect(margin, y, page_width - margin, y + height)
            remaining = page.insert_textbox(
                rect,
                value,
                fontsize=size,
                fontname=fontname,
                color=color,
                align=fitz.TEXT_ALIGN_LEFT,
            )
            if remaining >= 0:
                y += height - remaining + spacing
                return
            height += 80
            if height > page_height - (margin * 2):
                page = new_page()
                height = page_height - (margin * 2)

    def write_image(alt: str, url: str):
        nonlocal y
        source = _resolve_markdown_image_url(url)
        image_bytes = None
        try:
            if source.startswith(("http://", "https://")):
                response = requests.get(source, timeout=8)
                response.raise_for_status()
                image_bytes = response.content
                pix = fitz.Pixmap(image_bytes)
            elif os.path.exists(source):
                pix = fitz.Pixmap(source)
            else:
                write_text(f"Image: {alt or source}", size=10, color=(0.35, 0.35, 0.35))
                return

            scale = min(content_width / pix.width, max_image_height / pix.height, 1)
            width = pix.width * scale
            height = pix.height * scale
            ensure_space(height + 34)
            x = margin + ((content_width - width) / 2)
            rect = fitz.Rect(x, y, x + width, y + height)
            if image_bytes is not None:
                page.insert_image(rect, stream=image_bytes)
            else:
                page.insert_image(rect, filename=source)
            y += height + 8
            if alt:
                write_text(alt, size=9, color=(0.4, 0.4, 0.4), spacing=10)
        except Exception:
            write_text(f"Image: {alt or source}", size=10, color=(0.35, 0.35, 0.35))

    for raw_line in text.splitlines():
        line = raw_line.strip()
        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            write_image(image_match.group(1), image_match.group(2))
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            write_text(
                _plain_markdown_line(heading_match.group(2)),
                size=max(13, 22 - (level * 2)),
                color=(0, 0, 0),
                spacing=12,
            )
            continue

        if line.startswith(("- ", "* ")):
            write_text(f"- {_plain_markdown_line(line[2:])}", size=11)
            continue

        write_text(_plain_markdown_line(line), size=11)

    doc.save(file_path, garbage=4, deflate=True)
    doc.close()


def _fit_docx_images_to_page(doc) -> None:
    """Constrain generated DOCX images to the document content width."""
    from docx.shared import Inches

    section = doc.sections[0]
    content_width = section.page_width - section.left_margin - section.right_margin
    max_height = Inches(6.5)

    for shape in doc.inline_shapes:
        if shape.width and shape.width > content_width:
            ratio = content_width / shape.width
            shape.width = content_width
            shape.height = int(shape.height * ratio)

        if shape.height and shape.height > max_height:
            ratio = max_height / shape.height
            shape.height = max_height
            shape.width = int(shape.width * ratio)


def _docx_content_width(doc):
    section = doc.sections[0]
    return section.page_width - section.left_margin - section.right_margin


def _render_markdown_table_to_docx(doc, rows: list[list[str]]) -> None:
    if not rows:
        return

    column_count = max(len(row) for row in rows)
    table = doc.add_table(rows=0, cols=column_count)
    table.style = "Table Grid"

    for row_index, row_values in enumerate(rows):
        cells = table.add_row().cells
        for cell_index in range(column_count):
            value = row_values[cell_index] if cell_index < len(row_values) else ""
            paragraph = cells[cell_index].paragraphs[0]
            paragraph.text = _plain_markdown_line(value)
            if row_index == 0:
                for run in paragraph.runs:
                    run.bold = True


def _is_markdown_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def _collect_markdown_table(lines: list[str], start: int) -> tuple[list[list[str]], int] | tuple[None, int]:
    if start + 1 >= len(lines):
        return None, start

    header_line = lines[start].strip()
    separator_line = lines[start + 1].strip()
    if "|" not in header_line or not _is_markdown_table_separator(separator_line):
        return None, start

    rows = [[cell.strip() for cell in header_line.strip("|").split("|")]]
    index = start + 2
    while index < len(lines) and "|" in lines[index]:
        rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
        index += 1

    return rows, index - 1


def _write_markdown_to_docx(text: str, file_path: str) -> None:
    """Render Markdown directly with python-docx when image fidelity matters."""
    from docx import Document

    doc = Document()
    lines = text.splitlines()
    index = 0

    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.strip()

        if not line:
            index += 1
            continue

        table_rows, table_end = _collect_markdown_table(lines, index)
        if table_rows:
            _render_markdown_table_to_docx(doc, table_rows)
            index = table_end + 1
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            alt_text = image_match.group(1).strip()
            image_path = _local_output_path(image_match.group(2).strip())
            if os.path.exists(image_path):
                try:
                    doc.add_picture(image_path, width=_docx_content_width(doc))
                    if alt_text:
                        doc.add_paragraph(alt_text, style="Caption")
                except Exception:
                    doc.add_paragraph(f"Image unavailable in DOCX export: {alt_text or image_path}")
            else:
                doc.add_paragraph(f"Image unavailable in DOCX export: {alt_text or image_path}")
            index += 1
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading_match:
            level = min(len(heading_match.group(1)), 4)
            doc.add_heading(_plain_markdown_line(heading_match.group(2)), level=level)
            index += 1
            continue

        if line.startswith(("- ", "* ")):
            doc.add_paragraph(_plain_markdown_line(line[2:]), style="List Bullet")
            index += 1
            continue

        ordered_match = re.match(r"^\d+\.\s+(.+)$", line)
        if ordered_match:
            doc.add_paragraph(_plain_markdown_line(ordered_match.group(1)), style="List Number")
            index += 1
            continue

        doc.add_paragraph(_plain_markdown_line(line))
        index += 1

    _fit_docx_images_to_page(doc)
    doc.save(file_path)


async def write_md_to_pdf(text: str, filename: str = "") -> str:
    """Converts Markdown text to a PDF file and returns the file path.

    Args:
        text (str): Markdown text to convert.

    Returns:
        str: The encoded file path of the generated PDF.
    """
    file_path = f"outputs/{filename[:60]}.pdf"

    try:
        use_pymupdf = os.name == "nt" and not ctypes.util.find_library("libgobject-2.0-0")
        export_text = _prepare_markdown_images_for_export(
            text,
            filename,
            "pymupdf" if use_pymupdf else "pdf",
        )
        if use_pymupdf:
            _write_md_to_pdf_with_pymupdf(export_text, file_path)
            print(f"Report written to {file_path} with PyMuPDF fallback")
            return urllib.parse.quote(file_path)

        # Resolve css path relative to this backend module to avoid
        # dependency on the current working directory.
        current_dir = os.path.dirname(os.path.abspath(__file__))
        css_path = os.path.join(current_dir, "styles", "pdf_styles.css")
        
        # Preprocess image URLs for PDF compatibility
        processed_text = _preprocess_images_for_pdf(export_text)
        
        # Set base_url to current directory for resolving any remaining relative paths
        base_url = os.path.abspath(".")
        from md2pdf.core import md2pdf
        md2pdf(
               file_path,
               raw=processed_text,
               css=css_path,
               base_url=base_url,
            )
        print(f"Report written to {file_path}")
    except Exception as e:
        print(f"Error in converting Markdown to PDF: {e}")
        try:
            _write_md_to_pdf_with_pymupdf(
                _prepare_markdown_images_for_export(text, filename, "pymupdf"),
                file_path,
            )
            print(f"Report written to {file_path} with PyMuPDF fallback")
        except Exception as fallback_error:
            print(f"Error in fallback PDF export: {fallback_error}")
            return ""

    encoded_file_path = urllib.parse.quote(file_path)
    return encoded_file_path

async def write_md_to_word(text: str, filename: str = "") -> str:
    """Converts Markdown text to a DOCX file and returns the file path.

    Args:
        text (str): Markdown text to convert.

    Returns:
        str: The encoded file path of the generated DOCX.
    """
    file_path = f"outputs/{filename[:60]}.docx"

    try:
        from docx import Document
        from htmldocx import HtmlToDocx
        # Convert remote/data image URLs to local assets before handing the
        # document to htmldocx. python-docx cannot reliably embed remote URLs.
        processed_text = _prepare_markdown_images_for_export(text, filename, "docx")
        if _MARKDOWN_IMAGE_RE.search(processed_text):
            _write_markdown_to_docx(processed_text, file_path)
            print(f"Report written to {file_path}")
            return urllib.parse.quote(file_path)

        html = mistune.html(processed_text)
        # Create a document object
        doc = Document()
        # Convert the html generated from the report to document format
        HtmlToDocx().add_html_to_document(html, doc)
        _fit_docx_images_to_page(doc)

        # Saving the docx document to file_path
        doc.save(file_path)

        print(f"Report written to {file_path}")

        encoded_file_path = urllib.parse.quote(file_path)
        return encoded_file_path

    except Exception as e:
        print(f"Error in converting Markdown to DOCX: {e}")
        return ""
