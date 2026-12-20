"""Convert Wikipedia article HTML (MediaWiki action=parse output) into Markdown text.

Why not plain text: the facts JARVIS needs most (champions, records, results, the
current grid, infobox data such as team principal) live in TABLES, which the
plain-text extracts API throws away. Here:

* headings become Markdown headings with the Wikipedia anchor, "## Career { #Career }",
  so the existing chunker can split by section and link to the exact section;
* infoboxes become "Label: value" lines;
* data tables become one line per row, "Column: value; Column: value", with
  rowspan/colspan expanded, so every chunk of a table is readable on its own;
* references, navigation boxes, edit links, images and maintenance banners are removed;
* sections such as "References" or "External links" are skipped completely.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

REMOVE_SELECTORS = [
    "style", "script", "link", "meta", "sup.reference", "sup.noprint", ".mw-editsection", ".reflist", ".references",
    ".mw-references-wrap", ".navbox", ".navbox-styles", ".vertical-navbox", ".metadata", ".hatnote",
    ".shortdescription", ".mw-empty-elt", ".ambox", ".ombox", ".sistersitebox", ".noprint", "figure", ".thumb",
    ".gallery", ".portalbox", ".side-box", ".toc", "#toc", "img", ".mw-cite-backlink", ".sortkey", ".mw-ref",
    "span.flagicon", ".mw-collapsible-toggle",
]
HEADING_TAGS = {"h2": 2, "h3": 3, "h4": 4, "h5": 5}
_WS = re.compile(r"[ \t\u00a0]+")


def _text(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return _WS.sub(" ", str(node)).strip()
    return _WS.sub(" ", node.get_text(" ", strip=True)).replace(" ,", ",").replace(" .", ".").strip()


def _heading(node: Tag) -> tuple[int, str, str] | None:
    """(level, text, anchor) if node is a heading (old or new MediaWiki markup)."""
    if node.name == "div" and "mw-heading" in (node.get("class") or []):
        inner = node.find(list(HEADING_TAGS))
        return _heading(inner) if inner else None
    if node.name in HEADING_TAGS:
        headline = node.find(class_="mw-headline")
        anchor = (headline.get("id") if headline else None) or node.get("id") or ""
        text = _text(headline or node)
        return HEADING_TAGS[node.name], text, anchor
    return None


def _cell_text(cell: Tag) -> str:
    for br in cell.find_all("br"):
        br.replace_with(", ")
    return _text(cell).strip(" ,")


def table_to_grid(table: Tag) -> list[list[tuple[str, bool]]]:
    """Expand a table into a rectangular grid of (text, is_header) with row/colspans resolved."""
    grid: list[list[tuple[str, bool]]] = []
    pending: dict[tuple[int, int], tuple[str, bool]] = {}  # (row, col) -> cell carried down by rowspan
    rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
    for r, tr in enumerate(rows):
        row: list[tuple[str, bool]] = []
        col = 0
        cells = [c for c in tr.find_all(["th", "td"], recursive=False)]
        for cell in cells:
            while (r, col) in pending:
                row.append(pending.pop((r, col)))
                col += 1
            value = (_cell_text(cell), cell.name == "th")
            try:
                colspan = max(1, min(int(cell.get("colspan", 1)), 30))
                rowspan = max(1, min(int(cell.get("rowspan", 1)), 200))
            except ValueError:
                colspan = rowspan = 1
            for _ in range(colspan):
                row.append(value)
                for extra in range(1, rowspan):
                    pending[(r + extra, col)] = value
                col += 1
        while (r, col) in pending:
            row.append(pending.pop((r, col)))
            col += 1
        if row:
            grid.append(row)
    return grid


def table_to_lines(table: Tag) -> list[str]:
    classes = table.get("class") or []
    caption = table.find("caption")
    lines = [f"Table: {_text(caption)}"] if caption and _text(caption) else []

    if "infobox" in classes:
        for tr in table.find_all("tr"):
            th, td = tr.find("th"), tr.find("td")
            if th and td:
                label, value = _cell_text(th), _cell_text(td)
                if label and value:
                    lines.append(f"{label}: {value}")
            elif th and not td and _text(th):
                lines.append(f"{_text(th)}:")  # infobox sub-heading
            elif td and _text(td) and len(_text(td)) < 200:
                lines.append(_text(td))
        return lines

    grid = table_to_grid(table)
    if not grid:
        return lines
    header: list[str] = []
    body_start = 0
    for i, row in enumerate(grid):  # leading all-header rows form the column names
        if all(is_header for _, is_header in row):
            header = [h if not header or j >= len(header) or header[j] == h else f"{header[j]} {h}"
                      for j, (h, _) in enumerate(row)]
            body_start = i + 1
        else:
            break
    for row in grid[body_start:]:
        values = [v for v, _ in row]
        if not any(values):
            continue
        if header and len(header) == len(values):
            pairs, last = [], None
            for name, value in zip(header, values):
                if value and (name, value) != last:
                    pairs.append(f"{name}: {value}" if name else value)
                last = (name, value)
            lines.append("; ".join(pairs))
        else:
            lines.append(" | ".join(dict.fromkeys(v for v in values if v)))
    return lines


def html_to_markdown(html: str, title: str, skip_sections: list[str] | None = None, max_chars: int | None = None) -> str:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("div", class_="mw-parser-output") or soup
    for selector in REMOVE_SELECTORS:
        for node in root.select(selector):
            node.decompose()

    skip = {s.strip().lower() for s in (skip_sections or [])}
    out: list[str] = [f"# {title}", ""]
    skipping_level: int | None = None

    def emit(block: str) -> None:
        if skipping_level is None and block.strip():
            out.append(block)

    def walk(node: Tag) -> None:
        nonlocal skipping_level
        for child in list(node.children):
            if isinstance(child, NavigableString):
                text = _text(child)
                if len(text) > 30:
                    emit(text)
                continue
            if not isinstance(child, Tag):
                continue
            heading = _heading(child)
            if heading:
                level, text, anchor = heading
                if skipping_level is not None and level > skipping_level:
                    continue
                skipping_level = level if text.lower() in skip else None
                hashes = "#" * min(level, 4)
                emit(f"\n{hashes} {text}" + (f" {{ #{anchor} }}" if anchor else ""))
                continue
            if child.name == "p":
                emit(_text(child))
            elif child.name in ("ul", "ol"):
                for li in child.find_all("li", recursive=False):
                    text = _text(li)
                    if text:
                        emit(f"- {text}")
            elif child.name == "dl":
                for item in child.find_all(["dt", "dd"]):
                    emit(_text(item))
            elif child.name == "table":
                lines = table_to_lines(child)
                if lines:
                    emit("\n".join(lines))
            elif child.name == "blockquote":
                emit("> " + _text(child))
            elif child.name in ("div", "section", "span", "center"):
                walk(child)

    walk(root)
    text = "\n\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if max_chars and len(text) > max_chars:
        cut = text.rfind("\n", 0, max_chars)
        text = text[: cut if cut > max_chars * 0.8 else max_chars].rstrip() + "\n\n(Article truncated to keep the corpus small.)"
    return text
