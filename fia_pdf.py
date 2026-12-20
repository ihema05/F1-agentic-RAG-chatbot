"""Turn an FIA Formula 1 Regulations PDF into Markdown with one heading per article.

The 2026 regulations number their articles with the section letter, e.g. Section B
(Sporting) has "B1 ...", "B1.1 ...", "B1.1.2 ...". This module

1. extracts the text of every page (pypdf, pure Python, CPU only);
2. removes running headers/footers (lines that repeat on many pages once digits are
   ignored, e.g. "Issue 09 - 01 October 2026 ... Page 12 of 140");
3. drops table-of-contents pages (lines ending in dot leaders / page numbers);
4. turns article numbers into Markdown headings with an anchor, e.g.
       "## B6 PRACTICE { #b6 }"           (top-level article)
       "### B6.4 Free practice { #b6-4 }" (first sub-level)
   deeper numbers (B6.4.2) stay in the text, so the chunk keeps them;
5. records the page on which every article starts, so citations can link to
   "<pdf url>#page=N".
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

_DOT_LEADER = re.compile(r"(\.\s?){4,}\s*\d+\s*$")
_TRAILING_PAGE = re.compile(r"\s\d{1,3}\s*$")
_DIGITS = re.compile(r"\d+")
# A real article line never starts its text with these words; cross-references do.
_NOT_A_TITLE_START = {"and", "or", "to", "of", "in", "apply", "applies", "above", "below", "shall", "must",
                      "will", "is", "are", "may", "has", "have", "see", "refers"}


def extract_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def _norm(line: str) -> str:
    return _DIGITS.sub("#", " ".join(line.split())).lower()


def remove_repeated_lines(pages: list[str], min_share: float = 0.3) -> list[list[str]]:
    """Split pages into lines and drop lines that occur (digits ignored) on >= min_share of pages."""
    page_lines = [[ln.strip() for ln in page.splitlines() if ln.strip()] for page in pages]
    if len(page_lines) < 3:
        return page_lines
    counts = Counter()
    for lines in page_lines:
        counts.update({_norm(ln) for ln in lines})
    limit = max(3, int(len(page_lines) * min_share))
    repeated = {key for key, n in counts.items() if n >= limit}
    return [[ln for ln in lines if _norm(ln) not in repeated] for lines in page_lines]


def article_regex(letter: str) -> re.Pattern:
    # "B6", "B6.4", "B6.4.2", optionally preceded by "ARTICLE", followed by a title or the text.
    return re.compile(rf"^(?:ARTICLE\s+)?({letter}\d{{1,2}}(?:\.\d{{1,3}}){{0,4}})\.?(?:\s*[:\-–]\s*|\s+|$)(.*)$", re.IGNORECASE)


def is_toc_page(lines: list[str], pattern: re.Pattern) -> bool:
    """Contents pages: many dot leaders / trailing page numbers, or almost only article titles."""
    if not lines:
        return False
    toc_like = sum(1 for ln in lines if _DOT_LEADER.search(ln) or (pattern.match(ln) and _TRAILING_PAGE.search(ln) and len(ln) < 90))
    titles_only = sum(1 for ln in lines if (m := pattern.match(ln)) and m.group(1).count(".") <= 1 and len(ln) < 90)
    titled = any(ln.strip().lower() in ("contents", "table of contents") for ln in lines[:5])
    return (
        toc_like >= max(5, 0.4 * len(lines))
        or (titles_only >= 8 and titles_only >= 0.5 * len(lines))
        or (titled and toc_like >= 3)
    )


def anchor_for(number: str) -> str:
    return number.lower().replace(".", "-")


def _short_title(text: str, words: int = 10) -> str:
    text = text.strip()
    if len(text) <= 80 and not text.endswith((".", ";", ":")):
        return text
    return " ".join(text.split()[:words]).rstrip(",;:") + " ..."


def _version_key(number: str) -> tuple[int, ...]:
    return tuple(int(x) for x in number[1:].split("."))


def pdf_to_markdown(pages: list[str], letter: str, heading: str) -> tuple[str, dict[str, int]]:
    """Return (markdown, {anchor: page_number}) for one regulations section."""
    letter = letter.upper()
    pattern = article_regex(letter)
    cleaned = remove_repeated_lines(pages)
    out: list[str] = [f"# {heading}", ""]
    anchor_pages: dict[str, int] = {}
    last_top = 0
    last_key: tuple[int, ...] = ()
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            out.append(" ".join(buffer).strip())
            out.append("")
            buffer.clear()

    for page_no, lines in enumerate(cleaned, start=1):
        if is_toc_page(lines, pattern):
            continue
        i = 0
        while i < len(lines):
            line = lines[i]
            match = pattern.match(line)
            if match and not _DOT_LEADER.search(line):
                number, rest = match.group(1).upper(), match.group(2).strip()
                key = _version_key(number)
                top = key[0]
                depth = number.count(".")
                # Accept a heading only if the numbering is plausible. This protects against
                # cross-references such as "B3.1 and B3.2 apply ..." at the start of a line:
                #  - a new top-level article (B7) must come after the current one and have a
                #    short title (FIA prints them in capitals, e.g. "B7 POINTS");
                #  - a sub-article (B7.2) must belong to the current article and move forward.
                first_word = rest.split()[0].lower().strip(",;") if rest else ""
                title_like = len(rest) <= 70 and not rest.endswith(".")
                if first_word in _NOT_A_TITLE_START:
                    plausible = False
                elif depth == 0:
                    plausible = top > last_top and title_like
                elif depth == 1 and top > last_top and key[1] == 1:
                    plausible = True  # first sub-article of a new article whose title line was missed
                else:
                    plausible = top == last_top and key > last_key
                if key == (1,) and last_top >= 3 and title_like and first_word not in _NOT_A_TITLE_START:
                    # Numbering restarts at the first article: what came before was an
                    # undetected contents list. Throw it away and start again.
                    buffer.clear()
                    out[:] = [f"# {heading}", ""]
                    anchor_pages.clear()
                    plausible = True
                if plausible:
                    if not rest and i + 1 < len(lines) and not pattern.match(lines[i + 1]):
                        rest = lines[i + 1].strip()  # number on its own line, title on the next
                        i += 1
                    flush()
                    if depth <= 1:
                        anchor = anchor_for(number)
                        anchor_pages.setdefault(anchor, page_no)
                        hashes = "##" if depth == 0 else "###"
                        title = _short_title(rest) if rest else ""
                        out.append(f"{hashes} {number} {title}".rstrip() + f" {{ #{anchor} }}")
                        out.append("")
                        if rest and title != rest:  # long first sentence: keep it as body text
                            buffer.append(f"{number} {rest}")
                    else:
                        buffer.append(f"{number} {rest}".strip())
                    last_top, last_key = top, key
                    i += 1
                    continue
            # Plain text line: join wrapped lines into paragraphs.
            if buffer and (re.match(r"^([a-z]\)|[ivx]+\)|\(?[a-z]\)|•|-\s)", line)):
                flush()
            buffer.append(line)
            if line.endswith((".", ":", ";")) and len(line) < 60:
                flush()
            i += 1
        flush()
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text, anchor_pages
