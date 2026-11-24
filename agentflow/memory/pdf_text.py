"""Extract a PDF's text. Run as a script, in a process of its own, by `ingest.extract_pages`.

A crafted PDF of a few KB can keep pypdf busy for minutes or use a lot of memory. A separate process
can be killed, can be given a memory limit (Linux), and doesn't hold the API's secrets.

Usage: python -I pdf_text.py MAX_PAGES MAX_CHARS MAX_MEMORY_BYTES < file.pdf
Prints {"pages": [...]} or {"error": "..."}. Imports nothing from agentflow, so it starts fast.
"""

import contextlib
import json
import logging
import sys
from io import BytesIO
from typing import Any


def limit_memory(max_bytes: int) -> None:
    with contextlib.suppress(ImportError, OSError, ValueError):  # not available on Windows
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))


def extract(data: bytes, max_pages: int, max_chars: int) -> dict[str, Any]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(data))
        count = len(reader.pages)
        if count > max_pages:
            return {"error": f"PDF has {count} pages; the limit is {max_pages}"}
        pages: list[str] = []
        total = 0
        for page in reader.pages:
            # Broken fonts can yield lone surrogates, which can't be encoded later on.
            text = (page.extract_text() or "").encode("utf-8", "replace").decode("utf-8")
            total += len(text)
            if total > max_chars:
                return {"error": f"PDF has more than {max_chars:,} characters of text"}
            pages.append(text)
    except Exception as exc:  # pypdf raises many types on malformed files
        return {"error": f"Could not read PDF: {type(exc).__name__}: {str(exc)[:200]}"}
    return {"pages": pages}


def main() -> None:
    max_pages, max_chars, max_memory = (int(arg) for arg in sys.argv[1:4])
    limit_memory(max_memory)
    logging.disable(logging.CRITICAL)
    result = extract(sys.stdin.buffer.read(), max_pages, max_chars)
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))


if __name__ == "__main__":
    main()
