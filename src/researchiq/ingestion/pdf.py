"""Research-paper PDF parsing with PyMuPDF: title, authors, abstract, sections and page numbers.

Layout heuristics, in order of trust:
  1. The title is the text with the largest font size on page 1.
  2. A line is a heading if it is short and either numbered ("3 Method", "4.1 Datasets"), a well-known heading
     name ("Abstract", "Conclusion"), or set in bold / a larger size than the body text.
  3. The body font size is the most common size, weighted by characters.
  4. The References section is dropped, since cited titles would pollute search results.

Tested on generated single-column PDFs only. Real two-column papers use ``sort=True`` reading order, which is
usually right but not guaranteed, and scanned papers need OCR (not included).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

from ..schemas import Document, Section
from ..textutils import normalize_ws

_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{1,80})$")
_KNOWN = re.compile(
    r"^(abstract|introduction|background|related work|method|methods|methodology|approach|model|experiments?|"
    r"experimental setup|results?|results and discussion|discussion|analysis|limitations?|conclusions?|"
    r"conclusion and future work|future work|references|acknowledg(?:e)?ments|appendix.*)$",
    re.I,
)
_STOP_HEADINGS = re.compile(r"^(references|bibliography|acknowledg(?:e)?ments)$", re.I)


class PaperParseError(ValueError):
    """The file is not a readable PDF or contains no extractable text."""


def _lines(page: fitz.Page) -> list[dict]:
    """Return the page's text lines with their dominant font size and boldness."""
    out = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = normalize_ws("".join(s["text"] for s in spans))
            size = max(s["size"] for s in spans)
            bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
            out.append({"text": text, "size": round(size, 1), "bold": bool(bold), "block": id(block)})
    return out


def _clean_heading(text: str) -> str:
    match = _NUMBERED.match(text)
    return (match.group(2) if match else text).strip()


def load_paper_bytes(filename: str, data: bytes) -> Document:
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PaperParseError(f"'{filename}' is not a readable PDF") from exc
    if pdf.page_count == 0:
        raise PaperParseError(f"'{filename}' has no pages")

    pages = [_lines(p) for p in pdf]
    all_lines = [(ln, i + 1) for i, lines in enumerate(pages) for ln in lines]
    if not all_lines:
        raise PaperParseError(f"No extractable text in '{filename}' (scanned PDFs need OCR)")

    sizes = Counter()
    for ln, _ in all_lines:
        sizes[ln["size"]] += len(ln["text"])
    body = sizes.most_common(1)[0][0]

    # Title: the largest text on the first page, joined across consecutive lines.
    first = pages[0]
    biggest = max(ln["size"] for ln in first)
    title_lines = []
    for ln in first:
        if ln["size"] == biggest:
            title_lines.append(ln["text"])
        elif title_lines:
            break
    title = (
        normalize_ws(" ".join(title_lines))
        if biggest > body
        else Path(filename).stem.replace("_", " ").title()
    )

    sections: list[Section] = []
    heading, page_no, buf = "", 1, []
    authors_lines: list[str] = []
    started = False

    def flush() -> None:
        text = normalize_ws(" ".join(buf))
        if text and heading and not _STOP_HEADINGS.match(heading):
            sections.append(Section(heading=heading, text=text, page=page_no))
        buf.clear()

    stop = False
    for ln, page in all_lines:
        text = ln["text"]
        if ln["size"] == biggest and page == 1 and text in title_lines:
            continue
        is_heading = (
            len(text) <= 80
            and not text.endswith(".")
            and (
                _NUMBERED.match(text)
                or _KNOWN.match(text)
                or ((ln["bold"] or ln["size"] >= body * 1.15) and len(text.split()) <= 10)
            )
        )
        if is_heading:
            flush()
            heading, page_no, started = _clean_heading(text), page, True
            if _STOP_HEADINGS.match(heading):
                stop = True
            continue
        if stop:
            continue
        if not started:
            if page == 1 and len(authors_lines) < 2 and ln["size"] <= body * 1.3:
                authors_lines.append(text)
            continue
        if page != page_no and buf:
            flush()
            page_no = page
        elif not buf:
            page_no = page
        buf.append(text)
    flush()

    sections = [s for s in sections if len(s.text) > 20]
    if not sections:
        raise PaperParseError(f"Could not find any sections in '{filename}'")
    abstract = next((s.text for s in sections if s.heading.lower() == "abstract"), sections[0].text)
    meta_authors = (pdf.metadata or {}).get("author") or ""
    authors = meta_authors or next((a for a in authors_lines if "fictional" not in a.lower()), "")
    return Document(Document.make_id(data), Path(filename).name, "pdf", sections, title, authors, abstract)


def load_paper_path(path: str | Path) -> Document:
    path = Path(path)
    return load_paper_bytes(path.name, path.read_bytes())


def load_papers_dir(directory: str | Path) -> list[Document]:
    return [load_paper_path(p) for p in sorted(Path(directory).glob("*.pdf"))]
