import asyncio
import os
from typing import List, Union

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredCSVLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_community.document_loaders import BSHTMLLoader


# Directories to skip when walking the DOC_PATH tree.
# These typically contain build artefacts, dependency caches, or VCS metadata
# that should never be fed into the LLM as research context.
_SKIP_DIRS = {
    ".git", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", "bower_components",
    "venv", ".venv", "env", ".env",  # virtualenvs (the directory, not the file)
    ".idea", ".vscode", ".vs",
    "dist", "build", "out", "target",
    ".gradle", ".terraform", ".next", ".nuxt",
    "coverage", ".coverage", ".nyc_output",
    "vendor", "third_party", "thirdparty",
}

# Hard cap per file (in bytes). Anything larger is skipped to avoid OOM and
# to keep context size sane. 5 MB is well above any sensible source file.
_MAX_FILE_BYTES = 5 * 1024 * 1024

# Plain-text / source-code extensions that should be loaded via TextLoader.
# Anything not in this list AND not in the structured loader dict is skipped
# silently (binary blobs, lock files, images, fonts, etc.).
_TEXT_EXTENSIONS = {
    # Code
    "py", "pyi", "pyx", "pxd",
    "js", "jsx", "mjs", "cjs",
    "ts", "tsx", "cts",
    "java", "kt", "kts", "scala", "groovy",
    "go", "rs", "swift", "m", "mm",
    "c", "h", "cpp", "hpp", "cc", "cxx", "hh",
    "cs", "fs", "fsx", "vb",
    "rb", "rake", "gemspec",
    "php", "phtml",
    "pl", "pm", "t",
    "lua", "r",
    "sh", "bash", "zsh", "fish", "ps1", "bat", "cmd",
    "sql",
    # Web / markup
    "html", "htm", "xhtml", "xml", "svg",
    "css", "scss", "sass", "less",
    "vue", "svelte",
    # Data / config
    "json", "json5", "jsonc",
    "yml", "yaml",
    "toml", "ini", "cfg", "conf",
    "env", "properties",
    "csv", "tsv",
    # Docs / misc text
    "md", "markdown", "rst", "txt", "text",
    "tex", "adoc", "asciidoc",
    "log",
    # Build / CI
    "dockerfile", "containerfile",
    "gitignore", "gitattributes", "gitmodules",
    "editorconfig",
    "npmrc", "yarnrc", "prettierrc", "eslintrc",
}

# Extensions that are obviously binary and will explode TextLoader. Skip them
# silently instead of crashing the whole research task.
_BINARY_EXTENSIONS = {
    "png", "jpg", "jpeg", "gif", "bmp", "ico", "webp", "tiff", "tif",
    "mp3", "mp4", "wav", "ogg", "flac", "mov", "avi", "mkv", "webm",
    "ttf", "otf", "woff", "woff2", "eot",
    "zip", "tar", "gz", "bz2", "xz", "7z", "rar", "tgz",
    "pdf", "doc", "docx", "pptx", "xls", "xlsx",  # handled by structured loaders above
    "pyc", "pyo", "pyd", "so", "dll", "dylib", "class", "jar", "war",
    "exe", "bin", "o", "obj", "a", "lib",
    "db", "sqlite", "sqlite3",
    "lock",  # yarn.lock etc — huge, low signal
}


class DocumentLoader:
    """Load documents from a local path (file or directory).

    Extension of the original loader that also handles source code files
    (``.py``, ``.js``, ``.ts``, ``.json``, ``.yml``, ...) and skips noisy
    directories like ``.git`` and ``node_modules``.
    """

    def __init__(self, path: Union[str, List[str]]):
        self.path = path

    async def load(self) -> list:
        tasks: list = []
        file_paths: list = []

        if isinstance(self.path, list):
            for file_path in self.path:
                if os.path.isfile(file_path):
                    fp = self._prepare_file(file_path)
                    if fp:
                        tasks.append(fp["task"])
                        file_paths.append(file_path)

        elif isinstance(self.path, (str, bytes, os.PathLike)):
            root_path = os.fspath(self.path)
            if os.path.isfile(root_path):
                fp = self._prepare_file(root_path)
                if fp:
                    tasks.append(fp["task"])
                    file_paths.append(root_path)
            else:
                for root, dirs, files in os.walk(root_path, topdown=True):
                    # Prune skip-dirs in-place so os.walk doesn't descend into them
                    dirs[:] = [d for d in dirs if d.lower() not in _SKIP_DIRS]
                    for file in files:
                        file_path = os.path.join(root, file)
                        fp = self._prepare_file(file_path)
                        if fp:
                            tasks.append(fp["task"])
                            file_paths.append(file_path)

        else:
            raise ValueError(
                "Invalid type for path. Expected str, bytes, os.PathLike, or list thereof."
            )

        docs: list = []
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for file_path, result in zip(file_paths, results):
            if isinstance(result, Exception):
                print(f"[DocumentLoader] Skipped (load error): {file_path}: {result}")
                continue
            for page in result:
                if page.page_content:
                    docs.append({
                        "raw_content": page.page_content,
                        "url": os.path.basename(page.metadata.get("source", file_path)),
                    })

        if not docs:
            raise ValueError(
                "🤷 Failed to load any documents from DOC_PATH! "
                "Check that DOC_PATH points to a folder with readable files "
                "(.md, .txt, .py, .json, etc.)."
            )

        return docs

    def _prepare_file(self, file_path: str):
        """Decide whether a file should be loaded and how.

        Returns ``None`` to skip, otherwise a dict ``{"task": <coroutine>}``.
        """
        try:
            stat = os.stat(file_path)
        except OSError as e:
            print(f"[DocumentLoader] Skipped (stat error): {file_path}: {e}")
            return None

        if stat.st_size > _MAX_FILE_BYTES:
            print(
                f"[DocumentLoader] Skipped (>{_MAX_FILE_BYTES} bytes): {file_path}"
            )
            return None

        filename = os.path.basename(file_path)
        _, ext_dot = os.path.splitext(filename)
        ext = ext_dot.strip(".").lower()

        if ext in _BINARY_EXTENSIONS:
            return None

        loader = self._build_loader(file_path, ext)
        if loader is None:
            return None

        return {"task": self._safe_load(loader, file_path)}

    def _build_loader(self, file_path: str, ext: str):
        """Pick the right langchain loader for the file extension."""
        if ext == "pdf":
            return PyMuPDFLoader(file_path)
        if ext == "txt":
            return TextLoader(file_path, encoding="utf-8", autodetect_encoding=True)
        if ext in {"doc", "docx"}:
            return UnstructuredWordDocumentLoader(file_path)
        if ext == "pptx":
            return UnstructuredPowerPointLoader(file_path)
        if ext == "csv":
            return UnstructuredCSVLoader(file_path, mode="elements")
        if ext in {"xls", "xlsx"}:
            return UnstructuredExcelLoader(file_path, mode="elements")
        if ext in {"md", "markdown"}:
            return UnstructuredMarkdownLoader(file_path)
        if ext in {"html", "htm", "xhtml"}:
            return BSHTMLLoader(file_path)
        if ext in _TEXT_EXTENSIONS:
            return TextLoader(file_path, encoding="utf-8", autodetect_encoding=True)
        return None

    @staticmethod
    async def _safe_load(loader, file_path: str) -> list:
        """Load a document, swallowing per-file failures."""
        try:
            return loader.load()
        except Exception as e:
            print(f"[DocumentLoader] Skipped (load error): {file_path}: {e}")
            return []