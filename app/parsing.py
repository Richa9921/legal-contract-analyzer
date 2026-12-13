# app/parsing.py
import re

import pytesseract
from pdf2image import convert_from_path, pdfinfo_from_path

OCR_DPI = 300  # Tesseract reads small print better at 300 than at the default 200

# A line that starts a clause: "4. TERM", "4.2 Either party", "1.1(a) The", "Section 5.2", "ARTICLE IV".
# Roman numerals also accept l, 1 and |, because OCR often reads "III" as "Il".
# A bare "(a)" doesn't count, so sub-items stay with the sentence that introduces them.
CLAUSE_START = re.compile(
    r"""\s*(?:
        (?:[Ss]ection|SECTION|[Aa]rticle|ARTICLE|[Cc]lause|CLAUSE)\s+(?P<named>\d+(?:\.\d+)*|[IVXLCl1|]+)(?!\w)
        | (?P<number>\d+(?:\.\d+)+)[.):]?(?:\([a-z0-9]+\))*(?=\s+["“(A-Z]|\s*$)
        | (?P<top>\d+)[.)](?=\s+["“(A-Z]|\s*$)
    )""",
    re.VERBOSE,
)
# If the line before ends like this, the number is a wrapped cross-reference ("see Section / 7.2").
REFERENCE_END = re.compile(r"\b(?:sections?|articles?|clauses?|paragraphs?|and|or|to|in|under|of)$", re.IGNORECASE)


def parse_text_file(path):
    # utf-8-sig reads plain UTF-8 and also drops the invisible marker (BOM)
    # that some Windows editors put at the start of a file.
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read()


def parse_pdf_file(path):
    """OCR every page of a PDF. Needs the Tesseract and Poppler programs installed."""
    page_count = pdfinfo_from_path(path)["Pages"]
    text_parts = []
    # One page at a time, so a long scan doesn't hold every page image in memory.
    for number in range(1, page_count + 1):
        [page] = convert_from_path(path, dpi=OCR_DPI, first_page=number, last_page=number)
        text_parts.append(pytesseract.image_to_string(page))
    return "\n".join(text_parts)


def parse_document(path, extension):
    if extension.lower() == ".pdf":
        return parse_pdf_file(path)
    return parse_text_file(path)


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into chunks of chunk_size words, each repeating the last `overlap` words of the one before."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break  # otherwise the last chunk would only repeat the overlap
        start = end - overlap
    return chunks


def split_clauses(text, max_words=500):
    """Split a contract at its own clause numbers, keeping each section heading with its clauses.

    Unnumbered contracts and clauses longer than max_words fall back to chunk_text.
    """
    # Cut the text into segments, each starting at a numbered line.
    segments = [(False, [])]  # (is this a top-level number?, lines)
    previous = ""
    for line in text.splitlines():
        match = CLAUSE_START.match(line)
        if match and not REFERENCE_END.search(previous):
            number = match["named"] or match["number"] or match["top"]
            segments.append(("." not in number, []))
        segments[-1][1].append(line)
        previous = line.strip() or previous

    clauses = []
    heading = ""
    heading_used = True
    for is_top_level, lines in segments:
        content = "\n".join(lines).strip()
        if not content:
            continue
        if is_top_level:
            if not heading_used:
                clauses.append(heading)  # nothing followed it, so keep it as its own clause
            heading, heading_used = "", True
            if len(content.split()) <= 12 and not content.endswith((".", ";")):
                heading, heading_used = content, False
                continue
        if heading:
            content = f"{heading}\n{content}"
            heading_used = True
        clauses.extend([content] if len(content.split()) <= max_words else chunk_text(content, max_words))
    if not heading_used:
        clauses.append(heading)
    return clauses
